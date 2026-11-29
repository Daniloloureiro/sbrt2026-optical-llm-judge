from __future__ import annotations

import json

import httpx
import numpy as np

from optical_judge import (
    OpenAICompatibleOpticalJudge,
    compute_external_fragmentation,
    find_contiguous_blocks,
    generate_heuristic_candidates,
    summarize_network_regime,
    verify_physical_feasibility,
)


def test_fragmentation_and_contiguous_block_detection() -> None:
    # [0, 0, 1, 0, 0, 0, 1, 0] -> free slots = 6, largest contiguous free = 3 -> frag = 1 - 3/6 = 0.5
    mask = np.array([0, 0, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    assert compute_external_fragmentation(mask) == 0.5
    assert find_contiguous_blocks(mask, required_slots=2) == [(0, 2), (3, 3)]


def test_generate_candidates_and_llm_judge_selection() -> None:
    path0 = np.array([1, 1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8)
    path1 = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0], dtype=np.int8)
    masks = [path0, path1]

    candidates = generate_heuristic_candidates(
        path_masks=masks,
        path_osnr_margins_db=[3.2, 5.1],
        required_slots_per_path=[3, 3],
    )
    assert len(candidates) >= 2
    for cand in candidates:
        assert verify_physical_feasibility(cand, masks)

    regime = summarize_network_regime(
        masks, [compute_external_fragmentation(m) for m in masks]
    )

    target_id = candidates[-1].candidate_id

    def mock_vllm(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "selected_candidate_id": target_id,
                                    "confidence": 0.92,
                                    "signals": ["higher_osnr_margin", "anti_fragmentation"],
                                    "rationale": "Preserves contiguous spectrum on primary path.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    judge = OpenAICompatibleOpticalJudge(
        base_url="http://vllm.local/v1",
        model="Qwen/Qwen2.5-7B-Instruct",
        http_client=httpx.Client(transport=httpx.MockTransport(mock_vllm)),
    )
    decision = judge.select(regime, candidates, masks)
    assert decision.fallback_triggered is False
    assert decision.selected.candidate_id == target_id
    assert "higher_osnr_margin" in decision.decisive_signals


def test_hallucinated_candidate_id_triggers_physical_layer_fallback() -> None:
    masks = [
        np.array([0, 0, 0, 0, 1, 1, 0, 0], dtype=np.int8),
        np.array([1, 0, 0, 1, 1, 0, 0, 0], dtype=np.int8),
    ]
    candidates = generate_heuristic_candidates(
        path_masks=masks,
        path_osnr_margins_db=[4.0, 4.5],
        required_slots_per_path=[2, 2],
    )
    regime = summarize_network_regime(
        masks, [compute_external_fragmentation(m) for m in masks]
    )

    def hallucinating_llm(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "selected_candidate_id": "cand_999_nonexistent",
                                    "confidence": 0.80,
                                    "decisive_signals": ["invalid"],
                                    "rationale": "Hallucinated ID.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    judge = OpenAICompatibleOpticalJudge(
        http_client=httpx.Client(transport=httpx.MockTransport(hallucinating_llm))
    )
    decision = judge.select(regime, candidates, masks)
    assert decision.fallback_triggered is True
    assert decision.fallback_reason == "invalid_or_infeasible_candidate_id"
    assert verify_physical_feasibility(decision.selected, masks)
