# Level 1 retrieval results (test split)

Evidence Recall@B, Any-Hit@B and MRR at tau = 0.5, min_match = 3. 1309 of 1451 test questions evaluated (416 papers); excluded: 79 unanswerable, 20 no evidence, 42 figure/table only, 1 heading only. 205 heading evidence entries removed in 87 questions (design D5). Built by `experiments/analyze.py`.

## Dense (bge-base-en-v1.5): Recall@B

| Strategy | B = 500 | B = 1000 | B = 2000 |
|---|---:|---:|---:|
| `F` | 0.512 | 0.712 | 0.884 |
| `SEM` | 0.519 | 0.685 | 0.863 |
| `P` | 0.584 | 0.736 | 0.878 |
| `SEC` | 0.585 | 0.746 | 0.883 |
| `SEC+H` | 0.619 | 0.774 | 0.904 |

## Dense (bge-base-en-v1.5): Any-Hit@B

| Strategy | B = 500 | B = 1000 | B = 2000 |
|---|---:|---:|---:|
| `F` | 0.584 | 0.784 | 0.925 |
| `SEM` | 0.588 | 0.754 | 0.907 |
| `P` | 0.668 | 0.817 | 0.933 |
| `SEC` | 0.664 | 0.815 | 0.927 |
| `SEC+H` | 0.688 | 0.837 | 0.940 |

## Dense (bge-base-en-v1.5): MRR@B

| Strategy | B = 500 | B = 1000 | B = 2000 |
|---|---:|---:|---:|
| `F` | 0.381 | 0.410 | 0.422 |
| `SEM` | 0.371 | 0.401 | 0.416 |
| `P` | 0.482 | 0.508 | 0.520 |
| `SEC` | 0.482 | 0.510 | 0.522 |
| `SEC+H` | 0.520 | 0.547 | 0.557 |

## Dense (bge-base-en-v1.5): top-k cuts (secondary, from the B = 1000 runs)

| Strategy | Recall@1 | Recall@3 | Recall@5 | Any-Hit@1 | Any-Hit@3 | Any-Hit@5 |
|---|---:|---:|---:|---:|---:|---:|
| `F` | 0.221 | 0.441 | 0.573 | 0.270 | 0.516 | 0.649 |
| `SEM` | 0.226 | 0.450 | 0.577 | 0.258 | 0.514 | 0.649 |
| `P` | 0.295 | 0.520 | 0.627 | 0.365 | 0.610 | 0.714 |
| `SEC` | 0.299 | 0.534 | 0.646 | 0.364 | 0.615 | 0.724 |
| `SEC+H` | 0.337 | 0.560 | 0.679 | 0.414 | 0.636 | 0.749 |

## BM25: Recall@B

| Strategy | B = 500 | B = 1000 | B = 2000 |
|---|---:|---:|---:|
| `F` | 0.359 | 0.562 | 0.796 |
| `SEM` | 0.381 | 0.562 | 0.775 |
| `P` | 0.406 | 0.593 | 0.785 |
| `SEC` | 0.401 | 0.593 | 0.784 |
| `SEC+H` | 0.416 | 0.610 | 0.804 |

## BM25: Any-Hit@B

| Strategy | B = 500 | B = 1000 | B = 2000 |
|---|---:|---:|---:|
| `F` | 0.422 | 0.640 | 0.856 |
| `SEM` | 0.444 | 0.636 | 0.837 |
| `P` | 0.481 | 0.684 | 0.858 |
| `SEC` | 0.468 | 0.672 | 0.852 |
| `SEC+H` | 0.484 | 0.688 | 0.867 |

## BM25: MRR@B

| Strategy | B = 500 | B = 1000 | B = 2000 |
|---|---:|---:|---:|
| `F` | 0.245 | 0.278 | 0.296 |
| `SEM` | 0.259 | 0.297 | 0.318 |
| `P` | 0.306 | 0.344 | 0.362 |
| `SEC` | 0.303 | 0.343 | 0.362 |
| `SEC+H` | 0.313 | 0.352 | 0.372 |

## BM25: top-k cuts (secondary, from the B = 1000 runs)

| Strategy | Recall@1 | Recall@3 | Recall@5 | Any-Hit@1 | Any-Hit@3 | Any-Hit@5 |
|---|---:|---:|---:|---:|---:|---:|
| `F` | 0.126 | 0.291 | 0.415 | 0.150 | 0.348 | 0.480 |
| `SEM` | 0.128 | 0.345 | 0.479 | 0.153 | 0.403 | 0.550 |
| `P` | 0.157 | 0.370 | 0.488 | 0.192 | 0.435 | 0.571 |
| `SEC` | 0.160 | 0.383 | 0.499 | 0.190 | 0.444 | 0.572 |
| `SEC+H` | 0.164 | 0.390 | 0.507 | 0.197 | 0.453 | 0.583 |

## Chunks (test split, tuned parameters)

| Strategy | Chunks | Mean tokens |
|---|---:|---:|
| `F` | 16,810 | 126.5 |
| `SEM` | 23,142 | 91.9 |
| `P` | 20,276 | 103.8 |
| `SEC` | 16,421 | 128.2 |
| `SEC+H` | 16,421 | 128.2 |

Source runs:

- l1-test-F-dense-B500: `20261127-071143_l1-test-F-dense-B500_82317750`
- l1-test-F-dense-B1000: `20261127-070934_l1-test-F-dense-B1000_9e48c6a7`
- l1-test-F-dense-B2000: `20261127-071057_l1-test-F-dense-B2000_c2962001`
- l1-test-SEM-dense-B500: `20261127-073552_l1-test-SEM-dense-B500_7b2bdb59`
- l1-test-SEM-dense-B1000: `20261127-072457_l1-test-SEM-dense-B1000_af144f04`
- l1-test-SEM-dense-B2000: `20261127-073232_l1-test-SEM-dense-B2000_ed741c7c`
- l1-test-P-dense-B500: `20261127-071618_l1-test-P-dense-B500_cf0542b6`
- l1-test-P-dense-B1000: `20261127-071226_l1-test-P-dense-B1000_a0ba48f2`
- l1-test-P-dense-B2000: `20261127-071534_l1-test-P-dense-B2000_a099cc0f`
- l1-test-SEC-dense-B500: `20261127-072012_l1-test-SEC-dense-B500_17732243`
- l1-test-SEC-dense-B1000: `20261127-071648_l1-test-SEC-dense-B1000_7a666fb8`
- l1-test-SEC-dense-B2000: `20261127-071934_l1-test-SEC-dense-B2000_4752bdf7`
- l1-test-SEC+H-dense-B500: `20261127-072422_l1-test-SEC+H-dense-B500_2f4b5872`
- l1-test-SEC+H-dense-B1000: `20261127-072043_l1-test-SEC+H-dense-B1000_1370734c`
- l1-test-SEC+H-dense-B2000: `20261127-072338_l1-test-SEC+H-dense-B2000_830eb7ca`
- l1-test-F-bm25-B500: `20261127-075552_l1-test-F-bm25-B500_68865d62`
- l1-test-F-bm25-B1000: `20261127-075512_l1-test-F-bm25-B1000_40200e40`
- l1-test-F-bm25-B2000: `20261127-075530_l1-test-F-bm25-B2000_793d797a`
- l1-test-SEM-bm25-B500: `20261127-080452_l1-test-SEM-bm25-B500_abe529f2`
- l1-test-SEM-bm25-B1000: `20261127-075915_l1-test-SEM-bm25-B1000_b3fc8974`
- l1-test-SEM-bm25-B2000: `20261127-080204_l1-test-SEM-bm25-B2000_24ed6bb6`
- l1-test-P-bm25-B500: `20261127-075651_l1-test-P-bm25-B500_3a6c805c`
- l1-test-P-bm25-B1000: `20261127-075610_l1-test-P-bm25-B1000_d99a3ec9`
- l1-test-P-bm25-B2000: `20261127-075629_l1-test-P-bm25-B2000_7bf3d2cd`
- l1-test-SEC-bm25-B500: `20261127-075751_l1-test-SEC-bm25-B500_32319ef7`
- l1-test-SEC-bm25-B1000: `20261127-075709_l1-test-SEC-bm25-B1000_1344a615`
- l1-test-SEC-bm25-B2000: `20261127-075728_l1-test-SEC-bm25-B2000_92976318`
- l1-test-SEC+H-bm25-B500: `20261127-075854_l1-test-SEC+H-bm25-B500_3a4f60b1`
- l1-test-SEC+H-bm25-B1000: `20261127-075811_l1-test-SEC+H-bm25-B1000_1fe12149`
- l1-test-SEC+H-bm25-B2000: `20261127-075831_l1-test-SEC+H-bm25-B2000_76c3a8a3`
