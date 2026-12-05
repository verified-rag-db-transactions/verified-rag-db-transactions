# Corpus EDA (A7)

Written by `corpus/eda.py`. Do not edit by hand.

## 1. Chunks by source type, system and version

| source_type | system | version | chunks |
|---|---|---|---:|
| doc | postgresql | 13 | 351 |
| doc | postgresql | 15 | 363 |
| doc | postgresql | 17 | 785 |
| doc | sqlite | 3.54.1 | 592 |
| code | postgresql | 13 | 1,093 |
| code | postgresql | 15 | 1,111 |
| code | postgresql | 17 | 1,148 |
| code | sqlite | 3.54.1 | 1,466 |
| stackexchange | postgresql | - | 2,782 |
| stackexchange | sqlite | - | 864 |
| stackexchange | both | - | 4 |
| **total** |  |  | 10,559 |

Stack Exchange chunks have no version (`-`).

## 2. Chunk length in characters of `text`

| source_type | chunks | min | median | p90 | max |
|---|---:|---:|---:|---:|---:|
| doc | 2,091 | 33 | 995.0 | 1389.0 | 1,500 |
| code | 4,818 | 72 | 1064.5 | 1412.0 | 1,500 |
| stackexchange | 3,650 | 6 | 750.5 | 1305.0 | 1,500 |
| all | 10,559 | 6 | 950.0 | 1387.0 | 1,500 |

p90 uses linear interpolation (numpy default).

## 3. Stack Exchange answers

### 3a. Collected, indexed and held out, by site and system

| site | system | collected | indexed | held out | excluded (label curation) |
|---|---|---:|---:|---:|---:|
| dba | postgresql | 644 | 588 | 40 | 16 |
| dba | sqlite | 9 | 8 | 1 | 0 |
| dba | both | 1 | 1 | 0 | 0 |
| stackoverflow | postgresql | 1,791 | 1,609 | 120 | 62 |
| stackoverflow | sqlite | 822 | 717 | 90 | 15 |
| stackoverflow | both | 3 | 2 | 0 | 1 |
| **total** |  | 3,270 | 2,925 | 251 | 94 |

`collected` = rows of `answers.jsonl` (system as labeled there); `indexed` = `stackexchange_ids.csv`; `held out` = collected answers whose question is in `eval/eval_holdout_ids.csv` (126 of its 292 questions were collected); excluded = the rest.

### 3b. Answer score and accepted share

| set | answers | min score | median | p90 | max | accepted | accepted share | questions | answers per question | questions with an accepted answer | share of questions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| indexed | 2,925 | 1 | 2.0 | 11.0 | 540 | 1,466 | 50.1% | 2,210 | 1.32 | 1,466 | 66.3% |
| held out | 251 | 1 | 4.0 | 20.0 | 154 | 94 | 37.5% | 126 | 1.99 | 94 | 74.6% |

Scores are integers; p90 uses linear interpolation (numpy default), so it can fall between scores. Questions are counted by (site, question_id) among the answers in each set; a question accepts at most one answer, so sets with more answers per question tend to have a lower accepted share per answer.

Accepted share by the number of answers a question has in the set:

| set | answers (1-answer questions) | accepted | share | answers (questions with 2+) | accepted | share |
|---|---:|---:|---:|---:|---:|---:|
| indexed | 1,693 | 1,101 | 65.0% | 1,232 | 365 | 29.6% |
| held out | 50 | 35 | 70.0% | 201 | 59 | 29.4% |

### 3c. License counts

| license | collected | indexed |
|---|---:|---:|
| CC BY-SA 2.5 | 248 | 205 |
| CC BY-SA 3.0 | 1,643 | 1,459 |
| CC BY-SA 4.0 | 1,379 | 1,261 |

Indexed answers produce 3,650 chunks (1.25 per answer, max 7).

## 4. Raw files and bytes by part

| kind | system | version | files | bytes |
|---|---|---|---:|---:|
| code | postgresql | 13 | 15 | 1,121,121 |
| code | postgresql | 15 | 15 | 1,145,260 |
| code | postgresql | 17 | 16 | 1,170,611 |
| code | sqlite | 3.54.1 | 72 | 1,387,052 |
| docs | postgresql | 13 | 35 | 1,020,789 |
| docs | postgresql | 15 | 34 | 1,031,091 |
| docs | postgresql | 17 | 48 | 2,115,002 |
| docs | postgresql | all | 1 | 8,058 |
| docs | sqlite | 3.54.1 | 19 | 1,604,553 |
| docs | sqlite | all | 1 | 8,351 |
| **total** |  |  | 256 | 10,611,888 |

Doc and code files only (docs/ and code/ without the ingest logs); the total matches `check_raw.py` (256 files, 10,611,888 bytes). `answers.jsonl` (6,093,718 bytes) is not in that total.

## 5. Code files with the most chunks (top 15 of 118)

| system | version | file | chunks |
|---|---|---|---:|
| sqlite | 3.54.1 | src/btree.c | 397 |
| sqlite | 3.54.1 | src/pager.c | 284 |
| postgresql | 17 | src/backend/access/transam/xact.c | 187 |
| postgresql | 15 | src/backend/access/transam/xact.c | 179 |
| postgresql | 13 | src/backend/access/transam/xact.c | 175 |
| sqlite | 3.54.1 | src/wal.c | 174 |
| postgresql | 13 | src/backend/storage/lmgr/predicate.c | 160 |
| postgresql | 15 | src/backend/storage/lmgr/predicate.c | 160 |
| postgresql | 17 | src/backend/storage/lmgr/predicate.c | 158 |
| postgresql | 13 | src/backend/storage/lmgr/lock.c | 136 |
| postgresql | 15 | src/backend/storage/lmgr/lock.c | 136 |
| postgresql | 17 | src/backend/storage/lmgr/lock.c | 136 |
| postgresql | 17 | src/backend/access/transam/multixact.c | 121 |
| postgresql | 15 | src/backend/access/transam/multixact.c | 114 |
| postgresql | 13 | src/backend/access/transam/multixact.c | 110 |

## 6. Doc pages per system and version

| system | version | pages in sources.csv | pages with chunks | doc chunks | chunks per page |
|---|---|---:|---:|---:|---:|
| postgresql | 13 | 35 | 35 | 351 | 10.0 |
| postgresql | 15 | 34 | 34 | 363 | 10.7 |
| postgresql | 17 | 48 | 48 | 785 | 16.4 |
| sqlite | 3.54.1 | 19 | 19 | 592 | 31.2 |
| **total** |  | 138 | 136 | 2,091 |  |

The sources.csv total also counts the two license/copyright pages (`all`), which have no chunks.
