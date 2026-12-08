Results: 206 items; 95% paired bootstrap CIs over items (10000 resamples, seed 6120).

| Metric | budget: plain | budget: verify | budget: verify - plain |
|---|---|---|---|
| Correct | 23.8% | 20.9% | -2.9% [-9.7%, 3.9%] |
| Citation faithfulness | 23.7% | 27.3% | 3.6% [-2.4%, 9.6%] |
| Trap catch rate | 23.2% | 15.9% | -7.3% [-15.9%, 1.2%] |
| False rejections / general item | 0.00 | 0.01 | 0.01 [0.00, 0.02] |
| Tokens / query | 3722.48 | 5583.09 | 1860.61 [1605.05, 2131.95] |
| Latency (s) / query | 31.66 | 66.64 | 34.99 [32.06, 37.70] |
| GPU-seconds / query | 30.42 | 65.01 | 34.59 [31.67, 37.30] |
| LLM calls / query | 1.00 | 2.78 | 1.79 [1.67, 1.91] |

| Trap catch rate by group | n | budget: plain | budget: verify |
|---|---|---|---|
| conflicting | 16 | 12.5% | 6.2% |
| docs_vs_code | 4 | 25.0% | 0.0% |
| driver_vs_engine | 21 | 28.6% | 23.8% |
| outdated | 7 | 0.0% | 0.0% |
| wrong_semantics | 19 | 21.1% | 26.3% |
| wrong_system | 15 | 40.0% | 13.3% |
| corrected = yes | 58 | 24.1% | 15.5% |
