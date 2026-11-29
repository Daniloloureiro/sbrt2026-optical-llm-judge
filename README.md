# LLM-as-a-Judge for Dynamic Resource Allocation in Elastic Optical Networks (SBrT 2026)

[![DOI: 10.14209/sbrt.2026.1571299941](https://img.shields.io/badge/SBrT%202026-DOI%3A%2010.14209%2Fsbrt.2026.1571299941-111827?style=flat-square)](https://doi.org/10.14209/sbrt.2026.1571299941)
[![CI](https://github.com/Daniloloureiro/sbrt2026-optical-llm-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/Daniloloureiro/sbrt2026-optical-llm-judge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)

Sanitized architectural showcase, engineering notes, and self-contained reference companion for our peer-reviewed research published at **SBrT 2026** (*XLIV Brazilian Symposium on Telecommunications and Signal Processing*), developed at the **Applied Electromagnetism Laboratory (LEA — UFPA)**.

- **Published Paper:** [https://doi.org/10.14209/sbrt.2026.1571299941](https://doi.org/10.14209/sbrt.2026.1571299941)
- **Full-Scale Simulation Toolkit:** [LEA-UFPA/OpticalNetworkingGymV2](https://github.com/LEA-UFPA/OpticalNetworkingGymV2)

---

## Problem Statement

In **Elastic Optical Networks (EONs)**, Routing, Modulation, and Spectrum Assignment (**RMSA**) must satisfy strict physical-layer constraints—**spectrum contiguity**, **spectrum continuity**, and **Quality of Transmission (OSNR margin)**—under dynamic traffic arrivals.

Fixed greedy heuristics such as *K-Shortest-Path First-Fit* excel at low loads but suffer from severe spectrum fragmentation or QoT degradation as network regimes shift. Conversely, asking a raw LLM to directly output slot indices risks physical-layer collisions and unacceptable latency.

### Hybrid Candidate-Generation + LLM-as-a-Judge Architecture

Instead of unconstrained action generation, domain heuristics propose a compact set of **physically valid `CandidateAllocation` options** (`First-Fit`, `Best-Fit Anti-Fragmentation`, `QoT/Load-Balanced`), and an **LLM-as-a-Judge** arbitrates among those candidates conditioned on the macroscopic **Network Regime** (`global_utilization`, `mean_fragmentation`), protected by a deterministic feasibility guardrail:

```mermaid
flowchart LR
    Req["Dynamic Lightpath Request"] --> Heur["Domain Heuristics (First-Fit / Best-Fit / QoT-Aware)"]
    State["EON Spectrum Masks & OSNR"] --> Heur
    State --> Regime["NetworkRegimeSummary (Utilization & Fragmentation)"]
    Heur -->|"Feasible Candidates"| Judge["LLM-as-a-Judge (vLLM / Ollama Structured JSON)"]
    Regime --> Judge
    Judge --> Verify{"Physical Feasibility Guardrail"}
    Verify -->|"Valid & Contiguous"| Alloc["Commit Spectrum Allocation"]
    Verify -->|"Timeout / Invalid ID"| Fallback["Deterministic Regime-Aware Fallback"]
    Fallback --> Alloc
```

---

## Key Engineering Highlights

- **Zero Spectrum Collisions by Construction:** Even if an upstream LLM times out, drifts from the JSON schema, or hallucinates a non-existent `candidate_id`, `verify_physical_feasibility` enforces slot contiguity and OSNR thresholds before committing state.
- **Empirical Reasoning-Budget Findings:** See [`docs/REASONING_BUDGET_NOTES.md`](docs/REASONING_BUDGET_NOTES.md) for latency and schema-adherence trade-offs across compact (`~4B`) and mid-size (`~20B`) reasoning models under local inference.
- **Sanitized & Self-Contained:** Runs standalone in seconds with `numpy`, `pydantic`, and `httpx`—no proprietary lab topologies or external credentials required.

---

## Quickstart

```bash
git clone https://github.com/Daniloloureiro/sbrt2026-optical-llm-judge.git
cd sbrt2026-optical-llm-judge

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run linter & unit tests (fragmentation math, candidate feasibility & fallback)
ruff check src tests examples
pytest -v

# Run a synthetic 250-request dynamic EON episode
python examples/run_synthetic_episode.py
```

---

## Citation

If this architectural pattern or companion material is useful in your research, please cite our **SBrT 2026** paper:

```bibtex
@inproceedings{loureiro2026sbrt,
  title     = {{LLM}-as-a-Judge Applied to Dynamic Resource Allocation in Elastic Optical Networks},
  author    = {Loureiro, Danilo and others},
  booktitle = {XLIV Simp{\'o}sio Brasileiro de Telecomunica{\c{c}}{\~o}es e Processamento de Sinais (SBrT 2026)},
  year      = {2026},
  doi       = {10.14209/sbrt.2026.1571299941},
  url       = {https://doi.org/10.14209/sbrt.2026.1571299941}
}
```

## License

Companion code distributed under the [MIT License](LICENSE).
