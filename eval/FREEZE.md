# Trap set freeze — 2026-11-30

Frozen before verifier tuning (proposal §5). Tag: `trap-freeze-2026-11-30`.

## File (SHA-256)
| File | Items | SHA-256 |
|---|---|---|
| trap_set.csv | 82 | cd43be6d8be1290af3961ba262815cc77b8092843081a04ad59536259b3030de |

trap_set.csv (contracts.TestItem fields) is committed after the blind second
labeling (CP9), so the second labeler cannot see our labels; check it with
`shasum -a 256 trap_set.csv`.

## Counts
driver_vs_engine 21, wrong_semantics 19, conflicting 16, wrong_system 15, outdated 7, docs_vs_code 4

## General test set
Stack Exchange questions with gold answers from the docs, kept out of the index.
Frozen separately in its own branch and commit (124 items).

## Kept out of the index
`eval_holdout_ids.csv`: 292 questions (site, question_id) covering both eval sets and
their near-duplicates, unlabeled. The index is built from `corpus/stackexchange_ids.csv`
(2,925 answers / 2,210 questions), which contains none of them.

## Trap types and the checks meant to catch them
Not enforced in code; this is the hypothesis the per-type ablations test.
Any trap can also be caught by `support` alone.

| Trap type | Expected check | Why |
|---|---|---|
| wrong_system | system_version | claim holds for another database |
| outdated | system_version | claim holds for an older version |
| driver_vs_engine | engine_vs_driver | client-library behavior credited to the engine, or the reverse |
| conflicting | conflict | depends on a setting or sources disagree; both sides must be shown |
| docs_vs_code | conflict, support | docs and code disagree; code evidence does not support the claim |
| wrong_semantics | support | claim misstates engine behavior; no evidence backs it |

## Amendments
Questions and gold answers stay frozen; any later change to type labels is logged here, dated.
- 2026-11-30 (before the freeze): added `wrong_semantics`; 19 items re-typed.
- 2026-12-04: written overlap order for items that fit several types (labels unchanged): `driver_vs_engine` → `wrong_system` → `outdated` → `docs_vs_code` → `conflicting` → `wrong_semantics` (the last only when no other type fits).
- 2026-12-04: blind second labeling (A8, #50) done: 34 items, raw agreement 12/34, Cohen's kappa 0.214 (95% bootstrap CI 0.048 to 0.383). `trap_set.csv` committed; its SHA-256 matches the table above.
