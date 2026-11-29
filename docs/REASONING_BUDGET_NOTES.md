# Empirical Notes: Reasoning Budgets & Schema Adherence in Real-Time Judge Loops

When deploying local open-weight Large Language Models (via **vLLM** or **Ollama**) as online **LLM-as-a-Judge** arbiters over discrete optimization heuristics, control-plane latency and strict JSON schema adherence are primary operational constraints.

---

## 1. Reasoning Budget (`think`) Variance Across Model Families

Modern reasoning-capable open models expose thinking controls differently, producing markedly distinct tail-latency profiles under `temperature = 0.0` structured JSON tasks:

| Model Class | Thinking Parameter | Typical Latency | Thinking Tokens | Engineering Observation |
| :--- | :--- | :---: | :---: | :--- |
| **Compact Reasoning (`~4B`)** | `think = false` | `1.0s – 5.0s` | `0` | **Recommended for online loops.** Explicit JSON schema constraints guide candidate selection without chain-of-thought overhead. |
| **Compact Reasoning (`~4B`)** | `think = "low" \| "medium"` | `35s – 60s` | `2,100 – 3,900` | Unbounded reasoning drift on discrete numerical tables; unsuitable for tight simulation horizons. |
| **Mid-Size Reasoning (`~20B`)** | `think = "low"` | `~1.4s` | `~10` | **Optimal throughput/quality trade-off** when reasoning cannot be fully disabled (`think=false` is ignored by models trained with mandatory deliberation). |
| **Mid-Size Reasoning (`~20B`)** | `think = "medium"` | `~8.6s` | `~300` | High rationale quality for offline trace auditing and dataset distillation. |

---

## 2. Schema Drift & Defensive Parsing Patterns

Even under constrained JSON generation (`response_format={"type": "json_object"}`), small models exhibit recurring structural deviations:
1. **Field Alias Substitution:** Emitting `"signals"` instead of `"decisive_signals"` -> resolved deterministically via Pydantic `AliasChoices("decisive_signals", "signals")`.
2. **Root Array Wrapping:** Returning `[{...}]` instead of `{...}` on multi-candidate prompts -> caught by root object validation.
3. **Infeasible Slot Hallucination (if asked to output raw coordinates):** Asking an LLM to directly predict `(path_index, start_slot)` causes spectrum collisions. Instead, **domain heuristics must generate physically valid `CandidateAllocation` objects first**, restricting the LLM-as-a-Judge to **selecting among pre-verified candidate IDs** (`cand_1`, `cand_2`, ...) followed by a deterministic physical-layer contiguity/OSNR check (`verify_physical_feasibility`).
