# Level 2 end-to-end results (test split)

Answer F1 (official QASPER definition, maximum over annotators) on all 1451 test questions. Dense retrieval at B = 1000, DeepSeek (`deepseek-chat`, returned as deepseek-flash), temperature 0, prompt version 2. The answer type of a question is the type of its best-matching annotator in that run, so the per-type counts differ slightly between runs (design D7). Built by `experiments/analyze.py`.

| Run | Answer F1 | Extractive F1 (n) | Abstractive F1 (n) | Yes/no F1 (n) | Unanswerable F1 (n) | `Unanswerable` share | Mean answer words | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F` | 0.540 | 0.538 (774) | 0.247 (306) | 0.709 (203) | 0.881 (168) | 0.240 | 5.99 | 0 |
| `SEM` | 0.545 | 0.539 (765) | 0.242 (304) | 0.716 (204) | 0.888 (178) | 0.271 | 5.46 | 0 |
| `P` | 0.544 | 0.553 (775) | 0.231 (308) | 0.692 (198) | 0.900 (170) | 0.261 | 6.01 | 0 |
| `SEC` | 0.552 | 0.566 (779) | 0.241 (303) | 0.677 (198) | 0.895 (171) | 0.263 | 6.10 | 0 |
| `SEC+H` | 0.561 | 0.574 (772) | 0.232 (305) | 0.711 (201) | 0.908 (173) | 0.255 | 6.26 | 0 |
| *no-context* | 0.183 | 0.004 (696) | 0.007 (337) | 0.202 (188) | 0.970 (230) | 0.941 | 1.13 | 0 |
| *oracle* | 0.643 | 0.689 (785) | 0.297 (292) | 0.665 (200) | 0.994 (174) | 0.263 | 6.24 | 0 |

Source runs:

- l2-test-F-dense-B1000: `20261127-073904_l2-test-F-dense-B1000_57d5db38`
- l2-test-SEM-dense-B1000: `20261127-075048_l2-test-SEM-dense-B1000_bb88e1c3`
- l2-test-P-dense-B1000: `20261127-074441_l2-test-P-dense-B1000_6e7ff9c2`
- l2-test-SEC-dense-B1000: `20261127-074659_l2-test-SEC-dense-B1000_fd8149eb`
- l2-test-SEC+H-dense-B1000: `20261127-074831_l2-test-SEC+H-dense-B1000_a7ce1075`
- l2-test-no-context: `20261127-074126_l2-test-no-context_bd63bdc9`
- l2-test-oracle: `20261127-074254_l2-test-oracle_4f329746`
