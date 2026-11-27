# RQ4: parser robustness (Level 1, test subset, dense, B = 1000)

Coverage threshold tau = 0.5. Recall is normalised by the evidence locatable in each run's documents (design D10). Source runs: see `rq4_level1.json`.

| Source | Strategy | Papers | Evaluated | Unlocatable entries | Unlocatable rate | Excluded (unlocatable) | Chunks (mean tokens) | Recall@1000 | Any-Hit@1000 | MRR |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| qasper | `F` | 100 | 302 | 23 / 1084 | 0.021 | 0 | 4220 (127) | 0.724 | 0.791 | 0.416 |
| qasper | `SEC+H` | 100 | 302 | 23 / 1084 | 0.021 | 0 | 4093 (129) | 0.756 | 0.828 | 0.545 |
| pdf-parser | `F` | 100 | 301 | 29 / 1084 | 0.027 | 1 | 4281 (127) | 0.715 | 0.781 | 0.390 |
| pdf-parser | `SEC+H` | 100 | 301 | 29 / 1084 | 0.027 | 1 | 4319 (124) | 0.764 | 0.821 | 0.523 |
| plaintext | `F` | 100 | 294 | 56 / 1084 | 0.052 | 8 | 5497 (127) | 0.641 | 0.714 | 0.318 |
| plaintext | `SEC+H` | 100 | 294 | 56 / 1084 | 0.052 | 8 | 5899 (118) | 0.695 | 0.772 | 0.423 |

**Common evidence.** Only evidence locatable in all three sources (1020 annotator entries), on the questions evaluated in every run:

| Source | Strategy | Questions | Recall@1000 | Any-Hit@1000 | MRR |
|---|---|---:|---:|---:|---:|
| qasper | `F` | 294 | 0.717 | 0.782 | 0.408 |
| qasper | `SEC+H` | 294 | 0.751 | 0.823 | 0.538 |
| pdf-parser | `F` | 294 | 0.715 | 0.779 | 0.390 |
| pdf-parser | `SEC+H` | 294 | 0.758 | 0.813 | 0.512 |
| plaintext | `F` | 294 | 0.641 | 0.714 | 0.318 |
| plaintext | `SEC+H` | 294 | 0.696 | 0.772 | 0.423 |

Runs:

- qasper / `F`: `20261127-083940_rq4-test-qasper-F-dense-B1000_b239d16e`
- qasper / `SEC+H`: `20261127-083947_rq4-test-qasper-SEC+H-dense-B1000_f182f7be`
- pdf-parser / `F`: `20261127-083959_rq4-test-pdf-parser-F-dense-B1000_df9e77a4`
- pdf-parser / `SEC+H`: `20261127-084021_rq4-test-pdf-parser-SEC+H-dense-B1000_cd4be7b7`
- plaintext / `F`: `20261127-084105_rq4-test-plaintext-F-dense-B1000_a69e0660`
- plaintext / `SEC+H`: `20261127-084133_rq4-test-plaintext-SEC+H-dense-B1000_c98d4c5d`
