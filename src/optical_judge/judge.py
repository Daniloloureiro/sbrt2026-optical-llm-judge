from __future__ import annotations

import json
import time
from dataclasses import asdict

import httpx
import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from optical_judge.spectrum import CandidateAllocation


class NetworkRegimeSummary(BaseModel):
    global_utilization: float = Field(..., ge=0.0, le=1.0)
    mean_fragmentation: float = Field(..., ge=0.0, le=1.0)
    regime_label: str


class JudgeVerdictSchema(BaseModel):
    """Structured output contract returned by the LLM-as-a-Judge."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    selected_candidate_id: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    decisive_signals: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("decisive_signals", "signals"),
    )
    rationale: str


class VerifiedDecision(BaseModel):
    selected: CandidateAllocation
    judge_source: str
    fallback_triggered: bool
    fallback_reason: str | None = None
    latency_ms: float
    decisive_signals: list[str]
    rationale: str


def summarize_network_regime(path_masks: list[np.ndarray], fragmentations: list[float]) -> NetworkRegimeSummary:
    util = float(np.mean([np.mean(m != 0) for m in path_masks])) if path_masks else 0.0
    frag = float(np.mean(fragmentations)) if fragmentations else 0.0
    if util >= 0.65:
        label = "congested_spectrum"
    elif frag >= 0.45:
        label = "high_fragmentation"
    else:
        label = "nominal_light_load"
    return NetworkRegimeSummary(
        global_utilization=round(util, 4),
        mean_fragmentation=round(frag, 4),
        regime_label=label,
    )


def verify_physical_feasibility(
    candidate: CandidateAllocation,
    path_masks: list[np.ndarray],
    min_osnr_margin_db: float = 1.5,
) -> bool:
    """Deterministic physical-layer guardrail verifying contiguity, bounds, and OSNR margin."""
    if candidate.path_index < 0 or candidate.path_index >= len(path_masks):
        return False
    mask = path_masks[candidate.path_index]
    end_slot = candidate.start_slot + candidate.num_slots
    if candidate.start_slot < 0 or end_slot > len(mask):
        return False
    if np.any(mask[candidate.start_slot:end_slot] != 0):
        return False
    return candidate.osnr_margin_db >= min_osnr_margin_db


class RegimeAwareReferenceJudge:
    """Deterministic multi-criteria reference judge adapting weights to network regime."""

    def select(
        self,
        regime: NetworkRegimeSummary,
        candidates: list[CandidateAllocation],
        path_masks: list[np.ndarray],
    ) -> VerifiedDecision:
        if not candidates:
            raise ValueError("candidates cannot be empty")

        t0 = time.perf_counter()
        if regime.regime_label == "high_fragmentation":
            w_frag, w_util, w_osnr = 0.60, 0.25, 0.15
        elif regime.regime_label == "congested_spectrum":
            w_frag, w_util, w_osnr = 0.40, 0.45, 0.15
        else:
            w_frag, w_util, w_osnr = 0.30, 0.30, 0.40

        max_osnr = max(c.osnr_margin_db for c in candidates) or 1.0

        def _score(c: CandidateAllocation) -> float:
            norm_osnr = c.osnr_margin_db / max_osnr
            return (
                w_frag * (1.0 - c.post_fragmentation)
                + w_util * (1.0 - c.path_utilization)
                + w_osnr * norm_osnr
            )

        feasible = [c for c in candidates if verify_physical_feasibility(c, path_masks)]
        if not feasible:
            raise ValueError("No physically feasible candidates available")

        chosen = max(feasible, key=_score)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return VerifiedDecision(
            selected=chosen,
            judge_source="regime-aware-reference",
            fallback_triggered=False,
            latency_ms=latency_ms,
            decisive_signals=[regime.regime_label, f"heuristic:{chosen.heuristic_name}"],
            rationale=(
                f"Selected {chosen.candidate_id} ({chosen.heuristic_name}) under "
                f"{regime.regime_label} regime minimizing post-allocation fragmentation."
            ),
        )


class OpenAICompatibleOpticalJudge:
    """Online LLM-as-a-Judge client (vLLM / Ollama / OpenAI API) with physical-layer fallback."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        api_key: str = "",
        timeout_s: float = 10.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._client = http_client
        self._fallback = RegimeAwareReferenceJudge()

    def select(
        self,
        regime: NetworkRegimeSummary,
        candidates: list[CandidateAllocation],
        path_masks: list[np.ndarray],
    ) -> VerifiedDecision:
        if not candidates:
            raise ValueError("candidates cannot be empty")
        if len(candidates) == 1:
            return self._fallback.select(regime, candidates, path_masks)

        prompt_payload = {
            "regime": regime.model_dump(),
            "candidates": [asdict(c) for c in candidates],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an optical network control-plane LLM-as-a-Judge. "
                        "Given the current EON regime and feasible RMSA candidates, select the best "
                        "candidate balancing post_fragmentation, path_utilization, and osnr_margin_db. "
                        "Return strict JSON: {\"selected_candidate_id\": str, \"confidence\": float, "
                        "\"decisive_signals\": [str], \"rationale\": str}."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt_payload)},
            ],
        }

        t0 = time.perf_counter()
        try:
            url = f"{self.base_url}/chat/completions"
            if self._client is not None:
                resp = self._client.post(url, json=body, headers=headers, timeout=self.timeout_s)
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]
            verdict = JudgeVerdictSchema.model_validate_json(raw_content)
        except (httpx.HTTPError, ValidationError, ValueError, KeyError, IndexError, TypeError) as exc:
            fb = self._fallback.select(regime, candidates, path_masks)
            return fb.model_copy(
                update={
                    "fallback_triggered": True,
                    "fallback_reason": f"llm_error:{type(exc).__name__}",
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        by_id = {c.candidate_id: c for c in candidates}
        chosen = by_id.get(verdict.selected_candidate_id)

        if chosen is None or not verify_physical_feasibility(chosen, path_masks):
            fb = self._fallback.select(regime, candidates, path_masks)
            return fb.model_copy(
                update={
                    "fallback_triggered": True,
                    "fallback_reason": "invalid_or_infeasible_candidate_id",
                    "latency_ms": latency_ms,
                }
            )

        return VerifiedDecision(
            selected=chosen,
            judge_source=self.model,
            fallback_triggered=False,
            latency_ms=latency_ms,
            decisive_signals=verdict.decisive_signals,
            rationale=verdict.rationale,
        )
