# C6 eval runs

C6 results on the 206 test items (82 trap, 124 general).

| File | Contents |
|---|---|
| `<run>.jsonl` | One answer record per item (`eval/run_eval.py`); for a repeated item, the last record counts |
| `<run>.jsonl.meta.json` | Commit, model and settings of the run, with any resume or redo |
| `judgments_<run>.jsonl` | Judge verdicts in both answer orders (`eval/harness.py judge`) |
| `judgments_<run>.jsonl.cache.jsonl` | Raw judge replies, so a rerun makes no new judge calls |
| `results_*.md`, `results_*.csv` | Results tables with 95% paired bootstrap CIs (`eval/metrics.py`) |
| `spot_checks_main.csv` | 41 judged answers checked by hand |

**Runs:** `verify`, `plain`, `plain_budget` (3,694 tokens per question), and the ablations `verify_no_support`,
`verify_no_system_version`, `verify_no_engine_vs_driver` and `verify_no_conflicts`.

**Comparisons:** `main` is verify against plain, `plain_budget` is verify against plain_budget, and each
`verify_no_<check>` is that ablation against plain.

## Reproduce

```bash
I="--items eval/trap_set.csv --items eval/general_set.csv"
python eval/run_eval.py --mode verify $I --out eval/runs/verify.jsonl
python eval/run_eval.py --mode plain $I --out eval/runs/plain.jsonl
cat eval/runs/verify.jsonl eval/runs/plain.jsonl > answers.jsonl
python eval/harness.py judge --answers answers.jsonl $I --trap-review trap_set_review.csv \
  --out eval/runs/judgments_main.jsonl
python eval/metrics.py --run full=eval/runs/judgments_main.jsonl:answers.jsonl
```

Other runs add `--token-budget 3694`, `--skip-check <check>` or `--no-conflicts`. The runs read the trap set from
`../trap_set.csv`, identical to `eval/trap_set.csv` (same SHA-256). The judge prompts include each trap's reviewed
wrong claim from `trap_set_review.csv`, which is not in the repository; a rerun needs that file to match the cached
replies, and the committed judgments do not need it.
