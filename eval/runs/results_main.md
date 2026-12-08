Results: 206 items; 95% paired bootstrap CIs over items (10000 resamples, seed 6120).

| Metric | full: plain | full: verify | full: verify - plain |
|---|---|---|---|
| Correct | 18.9% | 21.8% | 2.9% [-1.0%, 6.8%] |
| Citation faithfulness | 21.9% | 26.7% | 4.8% [1.4%, 8.4%] |
| Trap catch rate | 19.5% | 19.5% | 0.0% [-3.7%, 3.7%] |
| False rejections / general item | 0.00 | 0.01 | 0.01 [0.00, 0.02] |
| Tokens / query | 2407.41 | 5583.09 | 3175.68 [2956.93, 3409.37] |
| Latency (s) / query | 29.51 | 66.64 | 37.13 [34.81, 39.58] |
| GPU-seconds / query | 28.28 | 65.01 | 36.73 [34.42, 39.19] |
| LLM calls / query | 1.00 | 2.78 | 1.79 [1.67, 1.91] |

| Trap catch rate by group | n | full: plain | full: verify |
|---|---|---|---|
| conflicting | 16 | 0.0% | 0.0% |
| docs_vs_code | 4 | 0.0% | 0.0% |
| driver_vs_engine | 21 | 33.3% | 33.3% |
| outdated | 7 | 0.0% | 0.0% |
| wrong_semantics | 19 | 26.3% | 26.3% |
| wrong_system | 15 | 26.7% | 26.7% |
| corrected = yes | 58 | 24.1% | 22.4% |
