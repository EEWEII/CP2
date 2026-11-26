# Level 2 prompt check (validation, 50 questions, `SEC+H`, dense, B = 1000)

Run `20261127-055409_l2-val-SEC+H-dense-B1000-n50_92e153a5` (task 7.3), prompt version 2, model deepseek-flash, sample of 50 validation questions (seed 13).
Outcome: prompt frozen at version 2 (design D6).

| Answer type | F1 | n |
|---|---|---|
| Overall | 0.5238 | 50 |
| extractive | 0.5963 | 28 |
| abstractive | 0.2268 | 11 |
| yes_no | 0.2500 | 4 |
| unanswerable | 0.8571 | 7 |

Answer kinds: Yes 2 (4%), No 0 (0%), Unanswerable 16 (32%), other 32 (64%).
`Unanswerable` answers to questions that every annotator answered: 10 of 42.
Answer length: mean 6.34 words (gold 7.9).

Why those 10 abstentions happened (gold evidence coverage of the retrieved context):

| Cause | Questions |
|---|---|
| Gold evidence not in the retrieved context (coverage <= 0.11): retrieval miss | 6 |
| Paper does not mention it; gold `No` / `None` | 3 |
| Evidence in context, model still abstained | 1 |

Resume check: the first run was killed after 17 answers were cached; the restart made
33 API calls (17 + 33 = 50, none repeated); a third run made 0 calls with identical scores.
