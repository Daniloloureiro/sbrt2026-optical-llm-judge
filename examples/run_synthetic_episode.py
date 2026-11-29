from __future__ import annotations

import numpy as np

from optical_judge import (
    RegimeAwareReferenceJudge,
    compute_external_fragmentation,
    generate_heuristic_candidates,
    summarize_network_regime,
)


def run_episode(policy: str, n_requests: int = 250, n_paths: int = 3, n_slots: int = 80, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    masks = [np.zeros(n_slots, dtype=np.int8) for _ in range(n_paths)]
    active_allocations: list[tuple[int, int, int, int]] = []  # (depart_step, path_idx, start, width)
    base_osnr_db = [6.2, 4.8, 3.4]
    judge = RegimeAwareReferenceJudge()

    blocked = 0
    frag_samples: list[float] = []

    for step in range(n_requests):
        # Release expired lightpaths
        remaining = []
        for depart, p_idx, start, width in active_allocations:
            if depart <= step:
                masks[p_idx][start : start + width] = 0
            else:
                remaining.append((depart, p_idx, start, width))
        active_allocations = remaining

        # Dynamic request arrival (modulation-dependent slot width per candidate path)
        base_width = int(rng.choice([2, 3, 4, 6], p=[0.35, 0.30, 0.25, 0.10]))
        req_widths = [base_width, base_width + 1, base_width + 2]
        osnr_margins = [
            base_osnr_db[i] - 1.8 * float(np.mean(masks[i] != 0)) for i in range(n_paths)
        ]

        candidates = generate_heuristic_candidates(
            path_masks=masks,
            path_osnr_margins_db=osnr_margins,
            required_slots_per_path=req_widths,
        )
        if not candidates:
            blocked += 1
            continue

        if policy == "first_fit":
            chosen = candidates[0]
        else:
            frags = [compute_external_fragmentation(m) for m in masks]
            regime = summarize_network_regime(masks, frags)
            decision = judge.select(regime, candidates, masks)
            chosen = decision.selected

        masks[chosen.path_index][chosen.start_slot : chosen.start_slot + chosen.num_slots] = 1
        holding_steps = int(rng.integers(12, 36))
        active_allocations.append(
            (step + holding_steps, chosen.path_index, chosen.start_slot, chosen.num_slots)
        )
        frag_samples.append(
            float(np.mean([compute_external_fragmentation(m) for m in masks]))
        )

    return {
        "blocking_rate_pct": round((blocked / n_requests) * 100.0, 2),
        "mean_fragmentation": round(float(np.mean(frag_samples)) if frag_samples else 0.0, 4),
    }


def main() -> None:
    ff = run_episode("first_fit")
    hj = run_episode("hybrid_judge")
    print("| Policy | Request Blocking (%) | Mean External Fragmentation |")
    print("|---|---:|---:|")
    print(f"| Static KSP First-Fit | `{ff['blocking_rate_pct']:.2f}%` | `{ff['mean_fragmentation']:.4f}` |")
    print(f"| Regime-Aware Judge Arbiter | `{hj['blocking_rate_pct']:.2f}%` | `{hj['mean_fragmentation']:.4f}` |")


if __name__ == "__main__":
    main()
