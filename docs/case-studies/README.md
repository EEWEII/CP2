# Application case demonstrations

Five case demonstrations of the Paper QA app (`app/streamlit_app.py`, design D11, task 11.4).
They show the main functions of the app on one real paper. They are demonstrations, not a
user study (proposal, out of scope).

**Setup.** All cases use the arXiv PDF of QASPER test paper 1911.09241, *Assessing the
Benchmarking Capacity of Machine Reading Comprehension Datasets*
(`cache/pdfs/1911.09241.pdf`, downloaded for RQ4). The app runs with its defaults:
Docling parsing, `SEC+H` chunks (target 128), bge-base-en-v1.5 dense retrieval, a
1000-token budget, and DeepSeek `deepseek-chat` with prompt version 2 at temperature 0.
The screenshots were taken on 2026-11-27 by `experiments/capture_case_studies.py`,
which starts the app and drives it in headless Microsoft Edge with Playwright. The text
of every answer is saved in `capture_log.json`. Rerunning the script reproduces the
screenshots; answers come from the LLM cache. On 2026-12-03 the app was changed to show
strategy names instead of code ids (Section+Heading for `SEC+H`, Fixed-size for `F`),
and the case screenshots were retaken: the answers and retrieved chunks are unchanged,
and each answer is now marked *(cached answer)*. The two integration-check screenshots
(`e2e-pass.png`, `e2e-fail.png`) are from 2026-11-27 and still show the code ids.

## Case 1: Uploading a paper

![Upload and parsing summary](images/case1-upload.png)

After the upload, a progress panel shows parsing, chunking and embedding. The page then
shows the paper title, 26 detected sections, 67 paragraphs and 59 `SEC+H` chunks. The
expanded *Detected sections* list shows the structure that chunking uses.

The list also shows the limits of PDF parsing (RQ4, design D9). Docling labelled the two
author names *Kentaro Inui* and *Akiko Aizawa* as section headings. The adapter only
drops front matter above the first heading after the title, so these names survive.
The second author block sits inside the two-column reading order, so the rest of the
introduction after it (starting mid-sentence) is filed under *Akiko Aizawa* instead of
*1 Introduction*. The text lines of Figure 1 (*Original context*,
*Anonymized question*, ...) also became headings. Answers are not affected in the cases
below, but a citation in these paragraphs would carry a wrong section label.

![Invalid file](images/case1-invalid-file.png)

A text file renamed to `not-a-paper.pdf` replaces the paper. The app shows a readable
error (*could not be parsed as a PDF (no PDF header)*), asks for another PDF, and
disables the question box until a paper is loaded.

## Case 2: A factual question with its citation

![Factual question with the cited evidence](images/case2-factual-citation.png)

*What was the baseline model?* The answer is **BERT-large**, cited as
`[6: 4.1 Experimental Settings]`. Expanding the citation shows the heading prefix and the
full text of the cited chunk, which contains the sentence *As the baseline model, we used
BERT-large*. This is a QASPER test question. Its gold answer is *BERT-large*, and the
cited paragraph is its gold evidence (example 1 in
`results/tables/qualitative_examples.md` shows the same question in the experiments).

## Case 3: A list answer

![List answer](images/case3-list-answer.png)

*What are all the datasets they experiment with?* The answer lists ten datasets: CoQA,
DuoRC, HotpotQA (distractor), SQuAD v1.1, SQuAD v2.0, ARC (Challenge), MCTest, MultiRC,
RACE and SWAG. It cites `[1: 4.1 Experimental Settings]`, where the paper lists them.
This is also a QASPER test question, and the answer matches its gold answer. The
section label tells the reader where to check the list.

## Case 4: A question the paper does not answer

![Unanswerable question](images/case4-unanswerable.png)

*Which programming language is the released code written in?* The paper does not say.
The app answers **Unanswerable** and states that the retrieved text does not answer the
question, instead of guessing (prompt contract, design D6). There is no citation
because there is no supporting evidence.

## Case 5: Comparing chunking strategies

With *Show retrieved chunks* on, the same question was asked with the default `SEC+H`
and then with the `F` baseline (fixed 128-token windows). The sidebar switch re-chunks
and re-indexes the paper (59 `SEC+H` chunks, 61 `F` chunks).

![SEC+H retrieved chunks](images/case5-strategy-SEC+H.png)

![F retrieved chunks](images/case5-strategy-F.png)

Both strategies answer **BERT-large** and cite a chunk from *4.1 Experimental Settings*.
What differs is the retrieved context:

- `SEC+H` chunks follow paragraph and section boundaries. Each chunk has one section
  label and a *Title > Section* prefix, and the cited chunk holds the whole "Models"
  paragraph (180 tokens).
- `F` windows cut through sentences and sections. Four of the eight windows span two
  sections (for example *3.1 Formulation; 3.2 Example Set of Requisite Skills*), several
  start mid-sentence, and the cited window starts with the end of the previous paragraph
  and stops mid-sentence (*... we fine-tuned*). The last window was cut to fit the budget.

For a reader who checks the evidence, `SEC+H` citations point to one coherent passage
with a clear location. `F` citations need more reading to find the relevant sentence.
The experiments measure the same effect: `SEC+H` has higher Evidence Recall@1000 and MRR
than `F` on the test split (`results/tables/significance_test.md`).

## Integration check: cited evidence vs. QASPER gold evidence

Task 12.3 checks the whole app, from PDF upload to cited answer, against QASPER's gold
evidence. `experiments/app_e2e_check.py` drives the app in the browser, as above, with
its defaults and *Show retrieved chunks* on. It ran on 2026-11-27.

**Questions.** They were chosen by a rule fixed before the run, not by hand. The rule
goes through the RQ4 subset papers in sorted id order, without 1911.09241 (used above).
From each paper it takes the first question that every annotator answered extractively
and whose usable gold evidence (design D5) can all be located in the app's Docling parse
of the PDF, so that a match is possible at all. The first 10 papers with such a question
give one question each.

**Pass rule.** A question passes when at least one cited chunk covers a gold evidence
paragraph with coverage >= 0.5 (the Level 1 metric, D5, `min_match` 3). For every
question, the check also records whether any retrieved chunk covers gold evidence
(retrieved), the Answer F1, and the question's Any-Hit@1000 in the RQ4 Docling run
(`rq4-test-pdf-parser-SEC+H-dense-B1000`).

The pass rule was set at one question at first. The first question failed, so the check
was extended to 10 (`tasks.md`, note under group 12).

| # | Paper | Question | App answer | F1 | Gold retrieved | Cited gold | RQ4 Any-Hit |
|---|---|---|---|---|---|---|---|
| 1 | 1603.07252 | What domain of text are they working with? | News | 1.00 | no | no | 0 |
| 2 | 1604.02201 | What high-resource language pair is the parent model trained on? | French-English | 1.00 | no | no | 0 |
| 3 | 1605.05166 | How is the gold standard defined? | Unanswerable | 0.00 | no | no | 0 |
| 4 | 1606.07043 | On which corpora do they evaluate on? | 20 Newsgroups and the i2b2 2008 Obesity Challenge | 0.92 | yes | **yes** | 1 |
| 5 | 1610.00479 | On which datasets do they evaluate their models? | entity typing task based on an entity dataset released by Xie et al. (2016), ... | 0.31 | yes | **yes** | 1 |
| 6 | 1610.09722 | what metrics are used to evaluate the models? | modified precision, recall, and F1; ...; mean reciprocal rank (MRR) | 0.53 | yes | **yes** | 1 |
| 7 | 1612.00866 | What new advances are included in this dataset? | deep parsing based on relatively recent advances in open-source NLP software, ... | 0.15 | no | no | 0 |
| 8 | 1702.02367 | Which neural network architecture do they use? | GRU | 0.11 | no | no | 0 |
| 9 | 1705.01306 | What were the five labels to be predicted in sub-task C? | very negative, negative, neutral, positive, very positive | 1.00 | yes | **yes** | 1 |
| 10 | 1706.00188 | What deep learning methods do they look at? | FastText, CNNs, LSTMs | 0.46 | yes | **yes** | 1 |

**Result: 5 of 10 pass.** The mean Answer F1 over the 10 questions is 0.548.

- **When the gold evidence was retrieved, the app cited it.** In all 5 such questions, a
  cited chunk covers a gold paragraph almost completely (coverage 0.96-0.99). The
  citation shows the paragraph under its own section label.
- **Every failure is a retrieval miss.** In none of the 5 failures does any retrieved
  chunk reach the threshold; the best union coverage is 0.31. In every case the app
  matches the experiments. Its "gold retrieved" equals the question's Any-Hit@1000 in the
  RQ4 Docling run for all 10 questions. The number of retrieved chunks read from the page
  also equals the count the app reports.
- **A failed match is not always a wrong answer.**
  - Questions 1 and 2 are answered correctly (F1 1.0) from passages the annotators did
    not mark. For example, question 1 cites *5 Experimental Setup* ("two datasets created
    from DailyMail news"), while the gold evidence is in the abstract and introduction.
  - Question 8's `GRU` is the abbreviation of one gold answer (*Gated Recurrent Units*),
    which token F1 does not credit.
  - Question 3 is answered `Unanswerable` without a citation.
  - Question 7 gives a general summary where the gold answer lists the system's parts
    (PETRARCH, PETRARCH2, scraping, geolocation, pipeline).
- **Read the 5/10 with care.** It measures agreement with QASPER's evidence annotation,
  not whether answers are supported (design D11). Ten questions is a small sample, so the
  rate is not an estimate of retrieval quality. Over all 301 questions evaluated in the
  RQ4 Docling run, `SEC+H` Any-Hit@1000 is 0.82 (`results/tables/rq4_level1.md`).

![A passing question: the cited chunk is the gold evidence paragraph](images/e2e-pass.png)

Question 4, a pass: the cited chunk under *4. Results and Discussion* is the gold
evidence paragraph.

![A failing question: a correct answer from a passage the annotators did not mark](images/e2e-fail.png)

Question 1, a fail: the answer is correct, but the cited chunk is not the annotated
evidence.

## Files

- `images/`: the screenshots above.
- `capture_log.json`: page text and answers recorded during the capture.
- `e2e_check.json`: the integration check. For each question it holds the question, gold
  answers and evidence, the app's answer, the cited and retrieved chunks with their
  coverage of each gold paragraph, and the RQ4 Level 1 result.
- `experiments/capture_case_studies.py`: the capture script (`pip install -e ".[dev]"`
  installs Playwright; it uses the installed Microsoft Edge).
- `experiments/app_e2e_check.py`: the integration-check script (same requirements).
