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
screenshots; answers come from the LLM cache.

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

## Files

- `images/`: the screenshots above.
- `capture_log.json`: page text and answers recorded during the capture.
- `experiments/capture_case_studies.py`: the capture script (`pip install -e ".[dev]"`
  installs Playwright; it uses the installed Microsoft Edge).
