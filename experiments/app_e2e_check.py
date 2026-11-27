"""End-to-end check of the Paper QA app against QASPER gold evidence (task 12.3).

Usage::

    python experiments/app_e2e_check.py [--n 10]

Picks ``n`` QASPER test questions by a fixed rule (below), uploads each paper's arXiv
PDF to the running app (``app/streamlit_app.py``, default settings, *Show retrieved
chunks* on), asks the question, and reads the answer, every cited chunk and every
retrieved chunk from the page. Cited and retrieved chunk texts are checked against the
question's gold evidence paragraphs with the Level 1 coverage metric (design D5,
``tau`` 0.5, ``min_match`` 3). The browser is driven as in ``capture_case_studies.py``
(Playwright, headless Microsoft Edge). Results go to ``docs/case-studies/e2e_check.json``,
screenshots of the first passing and the first failing question to
``docs/case-studies/images/``. Needs the DeepSeek API key (``.env``); answers already in
the LLM cache cost no API call.

Selection rule (fixed before running, not by hand): the RQ4 subset papers
(``results/tables/rq4_subset.json``) in sorted id order, without 1911.09241 (already
used by the case demonstrations). From each paper, the first question in QASPER order
whose annotators all answered it extractively, which has usable textual evidence (D5:
headings and ``FLOAT SELECTED`` removed), and whose usable evidence is all locatable in
the app's Docling parse of the PDF (D10), so that a match is possible at all. The first
``n`` papers with such a question give one question each.

Pass rule: at least one cited chunk covers at least one gold evidence paragraph with
coverage >= ``tau``. For every question the record also says whether any retrieved
chunk did (gold evidence retrieved at all), the Answer F1, and the question's Level 1
result in the RQ4 Docling run (``rq4-test-pdf-parser-SEC+H-dense-B1000``).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from capture_case_studies import OUT, URL, WIDTH, ask, shot, start_server, wait_idle
from playwright.sync_api import Locator, Page, sync_playwright

from sarag.answer_eval import score_answer
from sarag.evaluation import (DEFAULT_MIN_MATCH, DEFAULT_TAU, EvidenceLocator,
                              evidence_coverage, select_evidence)
from sarag.generation import clean_answer
from sarag.paper_qa import load_paper
from sarag.parsing import ParsedCache
from sarag.qasper import AnswerType, load_split

SUBSET = Path("results/tables/rq4_subset.json")
PDF_DIR = Path("cache/pdfs")
SKIP = {"1911.09241"}
RQ4_RUN = "rq4-test-pdf-parser-SEC+H-dense-B1000"
LABELLED_MARKER = re.compile(r"\[\d+: [^\]]*\]")
"""A citation marker as the app shows it, labelled with its section: ``[4: 5 Experimental Setup]``."""
RETRIEVED_HEADER = re.compile(r"^\[(\d+)\] (.*) · score (-?\d+\.\d+) · (\d+) tokens( \(cited\))?$")
"""Header line of one chunk in the app's *All n retrieved chunks* list."""
CAPTIONS = ("Heading prefix:", "Cut to fit the token budget")


def select_questions(n: int) -> list[dict]:
    ids = sorted(e["id"] for e in json.loads(SUBSET.read_text(encoding="utf-8"))["downloaded"])
    papers = {p.document.id: p for p in load_split("test")}
    cache = ParsedCache("cache/parsed")
    chosen = []
    for paper_id in ids:
        if paper_id in SKIP:
            continue
        pdf = PDF_DIR / f"{paper_id}.pdf"
        parsed = load_paper(pdf.read_bytes(), pdf.name, cache=cache)
        locator = EvidenceLocator(parsed.document, DEFAULT_TAU, DEFAULT_MIN_MATCH)
        for question in papers[paper_id].questions:
            if not question.annotations or any(
                    t is not AnswerType.EXTRACTIVE for t in question.answer_types):
                continue
            selected = select_evidence(question, papers[paper_id].document)
            if selected.exclusion is not None:
                continue
            gold = list(dict.fromkeys(e for a in selected.annotators for e in a.evidence))
            if all(locator.is_locatable(e) for e in gold):
                chosen.append({"pdf": pdf, "title": parsed.title, "question": question,
                               "gold": gold})
                break
        if len(chosen) == n:
            return chosen
    raise SystemExit(f"Only {len(chosen)} questions match the selection rule")


def rq4_records() -> dict[str, dict]:
    runs = sorted(d for d in Path("results").glob(f"*_{RQ4_RUN}_*") if (d / "summary.json").exists())
    if not runs:
        raise SystemExit(f"No completed {RQ4_RUN} run under results/")
    with (runs[-1] / "per_question.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return {"run_id": runs[-1].name, **{r["question_id"]: r for r in records}}


def strip_captions(text: str) -> str:
    return "\n".join(l for l in text.splitlines() if not l.startswith(CAPTIONS)).strip()


def retrieved_chunks(details_text: str) -> list[dict]:
    """Parse the *All n retrieved chunks* list into rank, label, score, tokens and text."""
    chunks: list[dict] = []
    for line in details_text.splitlines():
        header = RETRIEVED_HEADER.match(line.strip())
        if header:
            chunks.append({"number": int(header[1]), "label": header[2], "score": float(header[3]),
                           "n_tokens": int(header[4]), "cited": bool(header[5]), "lines": []})
        elif chunks:
            chunks[-1]["lines"].append(line)
    for chunk in chunks:
        chunk["text"] = strip_captions("\n".join(chunk.pop("lines")))
    return chunks


def upload(page: Page, pdf: Path, title: str) -> None:
    page.locator('input[type="file"]').set_input_files(str(pdf))
    page.wait_for_function(  # the new paper's title, not the previous paper's page
        """t => [...document.querySelectorAll('[data-testid="stMainBlockContainer"] h3')]
                   .some(h => h.innerText.trim() === t)""", arg=title, timeout=600_000)
    page.get_by_text("Ready: ask a question below.").wait_for(timeout=600_000)
    wait_idle(page)


def toggle_expander(expander: Locator, page: Page) -> None:
    expander.locator("summary").click()
    page.wait_for_timeout(600)


def check_question(page: Page, item: dict) -> dict:
    question, gold = item["question"], item["gold"]
    upload(page, item["pdf"], item["title"])
    message = ask(page, question.text)
    reply = page.get_by_test_id("stChatMessage").last
    shown_answer = reply.locator("strong").first.inner_text().strip()
    citations, retrieved = [], []
    expanders = reply.get_by_test_id("stExpander")
    for i in range(expanders.count()):
        expander = expanders.nth(i)
        # the summary text starts with the name of its arrow icon; keep the label line
        label = expander.locator("summary").inner_text().strip().splitlines()[-1].strip()
        toggle_expander(expander, page)
        details = expander.get_by_test_id("stExpanderDetails").inner_text()
        if label.startswith("["):
            text = strip_captions(details)
            citations.append({"label": label, "text": text, "coverage_of_gold":
                              [evidence_coverage(g, [text], DEFAULT_MIN_MATCH) for g in gold]})
        elif label.startswith("All "):
            retrieved = retrieved_chunks(details)
            toggle_expander(expander, page)  # collapse again for the screenshot
    clean = clean_answer(LABELLED_MARKER.sub("", shown_answer))
    best_cited = max((c for cit in citations for c in cit["coverage_of_gold"]), default=0.0)
    union = [evidence_coverage(g, [c["text"] for c in retrieved], DEFAULT_MIN_MATCH) for g in gold]
    return {
        "paper_id": question.paper_id,
        "pdf": item["pdf"].as_posix(),
        "title": item["title"],
        "question_id": question.id,
        "question": question.text,
        "gold_answers": [a.answer_text for a in question.annotations],
        "gold_evidence": gold,
        "app_message": message,
        "shown_answer": shown_answer,
        "answer": clean,
        "answer_f1": score_answer(clean, question).f1,
        "citations": citations,
        "retrieved": [{k: c[k] for k in ("number", "label", "score", "n_tokens", "cited")}
                      | {"coverage_of_gold": [evidence_coverage(g, [c["text"]], DEFAULT_MIN_MATCH)
                                              for g in gold]} for c in retrieved],
        "best_cited_coverage": best_cited,
        "retrieved_union_coverage": union,
        "gold_retrieved": max(union, default=0.0) >= DEFAULT_TAU,
        "passed": best_cited >= DEFAULT_TAU,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args(argv)
    items = select_questions(args.n)
    rq4 = rq4_records()
    for item in items:
        print(f"Selected {item['question'].paper_id} / {item['question'].text}")

    results, shots = [], {}
    server = start_server()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": WIDTH, "height": 900})
            page.goto(URL)
            page.get_by_text("Research paper (PDF)", exact=True).wait_for(timeout=120_000)
            wait_idle(page)
            page.get_by_text("Show retrieved chunks").click()
            wait_idle(page)
            for number, item in enumerate(items, start=1):
                result = check_question(page, item)
                record = rq4.get(result["question_id"], {})
                result["rq4_docling_level1"] = {
                    "exclusion": record.get("exclusion"),
                    **((record.get("metrics") or {}).get("budget") or {})}
                outcome = "pass" if result["passed"] else "fail"
                if outcome not in shots:
                    shots[outcome] = Path(shot(page, f"e2e-{outcome}")).as_posix()
                    result["screenshot"] = shots[outcome]
                results.append(result)
                print(f"{number:2d}. {result['paper_id']}: {outcome}; answer {result['answer']!r} "
                      f"(F1 {result['answer_f1']:.2f}); best cited coverage "
                      f"{result['best_cited_coverage']:.2f}; gold retrieved {result['gold_retrieved']}")
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=30)

    passed = sum(r["passed"] for r in results)
    summary = {
        "task": "12.3",
        "selection_rule": " ".join(__doc__.split("Selection rule (fixed before running, not by hand): ")[1]
                                   .split("\n\nPass rule")[0].split()),
        "pass_rule": " ".join(__doc__.split("Pass rule: ")[1].split("For every question")[0].split()),
        "app_settings": "defaults: Docling parsing, SEC+H (target 128), dense bge-base-en-v1.5, "
                        "budget 1000, deepseek-chat prompt v2, temperature 0",
        "tau": DEFAULT_TAU,
        "min_match": DEFAULT_MIN_MATCH,
        "rq4_run": rq4["run_id"],
        "n": len(results),
        "passed": passed,
        "pass_rate": passed / len(results),
        "gold_retrieved": sum(r["gold_retrieved"] for r in results),
        "mean_answer_f1": sum(r["answer_f1"] for r in results) / len(results),
        "screenshots": shots,
        "questions": results,
    }
    path = OUT / "e2e_check.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{passed}/{len(results)} passed; gold evidence retrieved for {summary['gold_retrieved']}; "
          f"mean Answer F1 {summary['mean_answer_f1']:.3f}. Saved to {path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
