from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CandidateAllocation:
    """Feasible RMSA candidate proposed by a domain heuristic."""

    candidate_id: str
    heuristic_name: str
    path_index: int
    start_slot: int
    num_slots: int
    osnr_margin_db: float
    post_fragmentation: float
    path_utilization: float


def compute_external_fragmentation(slot_mask: np.ndarray) -> float:
    """Compute external spectrum fragmentation in [0.0, 1.0]: 1 - (largest_free_block / total_free)."""
    free = slot_mask == 0
    total_free = int(np.sum(free))
    if total_free == 0:
        return 0.0

    # Find contiguous runs of free slots (value == 0)
    padded = np.concatenate(([False], free, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]
    largest_block = int(np.max(ends - starts)) if len(starts) > 0 else 0
    return round(1.0 - (largest_block / total_free), 4)


def find_contiguous_blocks(slot_mask: np.ndarray, required_slots: int) -> list[tuple[int, int]]:
    """Return (start_slot, block_length) for all free contiguous blocks >= required_slots."""
    if required_slots <= 0:
        raise ValueError("required_slots must be positive")

    free = slot_mask == 0
    padded = np.concatenate(([False], free, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    blocks: list[tuple[int, int]] = []
    for s, e in zip(starts, ends, strict=True):
        length = int(e - s)
        if length >= required_slots:
            blocks.append((int(s), length))
    return blocks


def simulate_post_allocation_fragmentation(
    slot_mask: np.ndarray,
    start_slot: int,
    num_slots: int,
) -> float:
    preview = slot_mask.copy()
    preview[start_slot : start_slot + num_slots] = 1
    return compute_external_fragmentation(preview)


def generate_heuristic_candidates(
    path_masks: list[np.ndarray],
    path_osnr_margins_db: list[float],
    required_slots_per_path: list[int],
    min_osnr_margin_db: float = 1.5,
) -> list[CandidateAllocation]:
    """Generate distinct feasible candidates from First-Fit, Best-Fit, and OSNR-Aware heuristics."""
    candidates: list[CandidateAllocation] = []
    seen_keys: set[tuple[int, int, int]] = set()

    def _add(heuristic: str, p_idx: int, start: int, width: int) -> None:
        key = (p_idx, start, width)
        if key in seen_keys:
            return
        seen_keys.add(key)
        mask = path_masks[p_idx]
        util = float(np.mean(mask != 0))
        post_frag = simulate_post_allocation_fragmentation(mask, start, width)
        candidates.append(
            CandidateAllocation(
                candidate_id=f"cand_{len(candidates) + 1}",
                heuristic_name=heuristic,
                path_index=p_idx,
                start_slot=start,
                num_slots=width,
                osnr_margin_db=round(path_osnr_margins_db[p_idx], 3),
                post_fragmentation=post_frag,
                path_utilization=round(util, 4),
            )
        )

    # 1. K-Shortest-Path First-Fit (lowest path index, lowest slot index)
    for p_idx, mask in enumerate(path_masks):
        if path_osnr_margins_db[p_idx] < min_osnr_margin_db:
            continue
        req = required_slots_per_path[p_idx]
        blocks = find_contiguous_blocks(mask, req)
        if blocks:
            _add("first_fit", p_idx, blocks[0][0], req)
            break

    # 2. Exact / Best-Fit (tightest contiguous free block across feasible paths to curb fragmentation)
    best_choice: tuple[int, int, int, int] | None = None  # (slack, p_idx, start, req)
    for p_idx, mask in enumerate(path_masks):
        if path_osnr_margins_db[p_idx] < min_osnr_margin_db:
            continue
        req = required_slots_per_path[p_idx]
        for start, length in find_contiguous_blocks(mask, req):
            slack = length - req
            if best_choice is None or slack < best_choice[0]:
                best_choice = (slack, p_idx, start, req)
    if best_choice is not None:
        _, p_idx, start, req = best_choice
        _add("best_fit_anti_frag", p_idx, start, req)

    # 3. Highest OSNR Margin + Least-Loaded Path
    feasible_paths = [
        p_idx
        for p_idx, margin in enumerate(path_osnr_margins_db)
        if margin >= min_osnr_margin_db
        and find_contiguous_blocks(path_masks[p_idx], required_slots_per_path[p_idx])
    ]
    if feasible_paths:
        best_qot_path = max(
            feasible_paths,
            key=lambda idx: (path_osnr_margins_db[idx], -float(np.mean(path_masks[idx] != 0))),
        )
        req = required_slots_per_path[best_qot_path]
        blocks = find_contiguous_blocks(path_masks[best_qot_path], req)
        _add("qot_load_balanced", best_qot_path, blocks[0][0], req)

    return candidates
