# General test set freeze — 2026-11-30

Stack Exchange questions with gold answers from the docs, kept out of the index.
Frozen before verifier tuning (proposal §5). Tag: `general-freeze-2026-11-30`.

## File (SHA-256)
| File | Items | SHA-256 |
|---|---|---|
| general_set.csv | 124 | cfe865c1b1996e90e8741dc39a202ad1fc93efbb2d5c5f643251bbbf83c9be36 |

contracts.TestItem fields, `split = general`, no trap type. Every gold citation points to a
page or source file in `data/raw` at the item's version.

## Counts
PostgreSQL 13 = 62, 15 = 16, 17 = 5; SQLite 3.54 = 41.
PostgreSQL version: the newest of 13 / 15 / 17 released when the question was posted
(earlier posts get 13); a question that names a version gets the newest of 13 / 15 / 17 not
newer than it.

## How it was sampled
- Pool (fixed before sampling): questions in the corpus's 41 Stack Overflow / DBA tag pairs
  that are not in the corpus, not held out, not near-duplicates and not trap candidates; not
  closed; question score >= 1; any date. 419 questions, shuffled once with seed 6120.
- Screened in that order (ranks 1–414): 150 accepted, 264 rejected (out of scope 114,
  gold not supportable from the corpus 97, unclear question 47, version out of range 6);
  every rejection is logged with its reason.
- 26 accepted items dropped because a corpus question asks the same thing and its answer
  gives the gold.

## Kept out of the index
All 124 questions are in `eval/eval_holdout_ids.csv` (on `c1-c2-trap-set`, #45); none is
in `corpus/stackexchange_ids.csv`.
