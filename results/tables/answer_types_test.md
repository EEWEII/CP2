# Per-answer-type analysis (test split, task 11.3)

Built by `experiments/analyze.py` from the Level 2 test runs and the Level 1 dense B = 1000 test runs. The answer type of a question is the type of its best-matching annotator in each run (design D7).

## Answer F1 by type, difference to `F`

| Run | Overall | Extractive | Abstractive | Yes/no | Unanswerable |
|---|---:|---:|---:|---:|---:|
| `F` | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| `SEM` | +0.004 | +0.001 | -0.004 | +0.006 | +0.007 |
| `P` | +0.004 | +0.015 | -0.016 | -0.017 | +0.019 |
| `SEC` | +0.012 | +0.028 | -0.005 | -0.033 | +0.014 |
| `SEC+H` | +0.021 | +0.036 | -0.015 | +0.002 | +0.027 |
| *no-context* | -0.357 | -0.535 | -0.240 | -0.507 | +0.089 |
| *oracle* | +0.103 | +0.151 | +0.051 | -0.044 | +0.113 |

## Abstention on answerable questions

`Unanswerable` answers to questions that every annotator answered (no annotator marked them unanswerable).

| Run | `Unanswerable` / answerable | Rate |
|---|---:|---:|
| `F` | 200 / 1208 | 0.166 |
| `SEM` | 235 / 1208 | 0.195 |
| `P` | 226 / 1208 | 0.187 |
| `SEC` | 228 / 1208 | 0.189 |
| `SEC+H` | 213 / 1208 | 0.176 |
| *no-context* | 1142 / 1208 | 0.945 |
| *oracle* | 208 / 1208 | 0.172 |

## Answer F1 by retrieval outcome

Questions split by the Level 1 run with the same chunking and budget: *hit* means Any-Hit@1000 = 1 (at least one gold evidence paragraph covered at tau = 0.5), *miss* means none was; *excluded* are the questions Level 1 does not evaluate (unanswerable, no evidence, figure/table or heading only). "Same retrieval" checks that the Level 2 run packed exactly the chunks of the Level 1 run (over the evaluated questions).

| Strategy | F1 on hit (n) | F1 on miss (n) | F1 on excluded (n) | Same retrieval |
|---|---:|---:|---:|---:|
| `F` | 0.562 (1026) | 0.393 (283) | 0.678 (142) | 1309 / 1309 |
| `SEM` | 0.570 (987) | 0.403 (322) | 0.688 (142) | 1309 / 1309 |
| `P` | 0.566 (1069) | 0.359 (240) | 0.692 (142) | 1309 / 1309 |
| `SEC` | 0.583 (1067) | 0.333 (242) | 0.692 (142) | 1309 / 1309 |
| `SEC+H` | 0.582 (1095) | 0.357 (214) | 0.709 (142) | 1309 / 1309 |

Source runs:

- l2-test-F-dense-B1000: `20261127-073904_l2-test-F-dense-B1000_57d5db38`
- l2-test-SEM-dense-B1000: `20261127-075048_l2-test-SEM-dense-B1000_bb88e1c3`
- l2-test-P-dense-B1000: `20261127-074441_l2-test-P-dense-B1000_6e7ff9c2`
- l2-test-SEC-dense-B1000: `20261127-074659_l2-test-SEC-dense-B1000_fd8149eb`
- l2-test-SEC+H-dense-B1000: `20261127-074831_l2-test-SEC+H-dense-B1000_a7ce1075`
- l2-test-no-context: `20261127-074126_l2-test-no-context_bd63bdc9`
- l2-test-oracle: `20261127-074254_l2-test-oracle_4f329746`
- l1-test-F-dense-B1000: `20261127-070934_l1-test-F-dense-B1000_9e48c6a7`
- l1-test-SEM-dense-B1000: `20261127-072457_l1-test-SEM-dense-B1000_af144f04`
- l1-test-P-dense-B1000: `20261127-071226_l1-test-P-dense-B1000_a0ba48f2`
- l1-test-SEC-dense-B1000: `20261127-071648_l1-test-SEC-dense-B1000_7a666fb8`
- l1-test-SEC+H-dense-B1000: `20261127-072043_l1-test-SEC+H-dense-B1000_1370734c`
