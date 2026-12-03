"""Screenshots of the Paper QA app for the case demonstrations (task 11.4).

Usage::

    python experiments/capture_case_studies.py [--pdf cache/pdfs/1911.09241.pdf]

Starts the Streamlit app (``app/streamlit_app.py``) on a local port, drives it with
Playwright in the installed Microsoft Edge (headless), and saves screenshots to
``docs/case-studies/images/``. The answers shown on the page are also written to
``docs/case-studies/capture_log.json`` so the case descriptions can be checked
against them. Needs the DeepSeek API key (``.env``); answers already in the LLM
cache cost no API call.

Cases (see ``docs/case-studies/README.md``):

1. Upload a paper: parsing summary and detected sections; then an invalid file.
2. A factual question with its citation expanded.
3. A list question (ten datasets) answered and cited from the paper.
4. A question the paper does not answer (``Unanswerable``).
5. Strategy comparison: the same question with ``SEC+H`` and with ``F``, retrieved
   chunks shown. The app shows them by name (Section+Heading, Fixed-size).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

PORT = 8599
URL = f"http://localhost:{PORT}"
WIDTH = 1400
OUT = Path("docs/case-studies")

Q_BASELINE = "What was the baseline model?"
Q_DATASETS = "What are all the datasets they experiment with?"
Q_OUT_OF_SCOPE = "Which programming language is the released code written in?"


def start_server() -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py",
         "--server.headless", "true", "--server.port", str(PORT),
         "--browser.gatherUsageStats", "false"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            time.sleep(1)
    proc.kill()
    raise SystemExit("The Streamlit server did not start")


def wait_idle(page: Page, timeout: float = 600_000) -> None:
    """Wait until the script run has finished (no spinner, no running status widget)."""
    page.wait_for_timeout(800)
    page.wait_for_function(
        """() => !document.querySelector('[data-testid="stSpinner"]')
               && !document.querySelector('[data-testid="stStatusWidget"] [data-testid="stStatusWidgetRunningIcon"]')
               && !document.body.innerText.includes('Running...')""",
        timeout=timeout,
    )
    page.wait_for_timeout(1200)


def shot(page: Page, name: str) -> str:
    """Full-height screenshot: grow the viewport to the main area's content height."""
    height = page.evaluate(
        """() => document.querySelector('[data-testid="stMainBlockContainer"]').scrollHeight""")
    # + room for the header bar and the chat input pinned to the bottom
    page.set_viewport_size({"width": WIDTH, "height": max(900, int(height) + 220)})
    page.wait_for_timeout(800)
    path = OUT / "images" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(path))
    page.set_viewport_size({"width": WIDTH, "height": 900})
    return str(path)


def ask(page: Page, question: str) -> str:
    before = page.get_by_test_id("stChatMessage").count()
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill(question)
    box.press("Enter")
    page.wait_for_function(
        f"() => document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= {before + 2}",
        timeout=300_000)
    wait_idle(page)
    return page.get_by_test_id("stChatMessage").last.inner_text()


def clear_history(page: Page) -> None:
    button = page.get_by_role("button", name="Clear question history")
    if button.count():
        button.click()
        wait_idle(page)


def expand(page: Page, pattern: str, last: bool = False) -> None:
    summaries = page.locator('[data-testid="stExpander"] summary').filter(has_text=re.compile(pattern))
    (summaries.last if last else summaries.first).click()
    page.wait_for_timeout(600)


def choose_strategy(page: Page, strategy: str) -> None:
    """Select a strategy by the name the app shows (for example ``Fixed-size``)."""
    page.get_by_test_id("stSelectbox").click()
    page.get_by_role("option", name=strategy, exact=True).click()
    wait_idle(page)
    page.get_by_text(f"{strategy} chunks", exact=True).wait_for(timeout=300_000)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pdf", type=Path, default=Path("cache/pdfs/1911.09241.pdf"))
    parser.add_argument("--invalid", type=Path, default=OUT / "images" / "not-a-paper.pdf")
    args = parser.parse_args(argv)
    args.invalid.parent.mkdir(parents=True, exist_ok=True)
    args.invalid.write_text("This is a plain text file renamed to .pdf.\n", encoding="utf-8")

    log: dict[str, object] = {"pdf": args.pdf.as_posix()}
    server = start_server()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": WIDTH, "height": 900})
            page.goto(URL)
            page.get_by_text("Research paper (PDF)", exact=True).wait_for(timeout=120_000)
            wait_idle(page)

            # Case 1: upload and parsing summary
            page.locator('input[type="file"]').set_input_files(str(args.pdf))
            page.get_by_text("Ready: ask a question below.").wait_for(timeout=600_000)
            wait_idle(page)
            expand(page, r"Detected sections")
            log["case1_upload"] = {"screenshot": shot(page, "case1-upload"),
                                   "page": page.get_by_test_id("stMainBlockContainer").inner_text()}

            # Case 2: factual question, citation expanded
            log["case2_baseline"] = {"answer": ask(page, Q_BASELINE)}
            expand(page, r"\[\d+\] ", last=False)
            log["case2_baseline"]["screenshot"] = shot(page, "case2-factual-citation")

            # Case 3: list question
            clear_history(page)
            log["case3_datasets"] = {"answer": ask(page, Q_DATASETS)}
            log["case3_datasets"]["screenshot"] = shot(page, "case3-list-answer")

            # Case 4: question outside the paper
            clear_history(page)
            log["case4_out_of_scope"] = {"answer": ask(page, Q_OUT_OF_SCOPE)}
            log["case4_out_of_scope"]["screenshot"] = shot(page, "case4-unanswerable")

            # Case 5: strategy comparison with retrieved chunks shown
            clear_history(page)
            page.get_by_text("Show retrieved chunks").click()
            wait_idle(page)
            log["case5_sec_h"] = {"answer": ask(page, Q_BASELINE)}
            expand(page, r"All \d+ retrieved chunks", last=True)
            log["case5_sec_h"]["screenshot"] = shot(page, "case5-strategy-SEC+H")
            log["case5_sec_h"]["retrieved"] = page.locator(
                '[data-testid="stExpander"]').last.inner_text()
            clear_history(page)
            choose_strategy(page, "Fixed-size")
            log["case5_f"] = {"answer": ask(page, Q_BASELINE)}
            expand(page, r"All \d+ retrieved chunks", last=True)
            log["case5_f"]["screenshot"] = shot(page, "case5-strategy-F")
            log["case5_f"]["retrieved"] = page.locator('[data-testid="stExpander"]').last.inner_text()

            # Case 1b: an invalid file replaces the paper and shows a readable error
            page.locator('input[type="file"]').set_input_files(str(args.invalid))
            page.get_by_text("Upload another PDF to try again.").wait_for(timeout=120_000)
            wait_idle(page)
            log["case1_invalid"] = {"screenshot": shot(page, "case1-invalid-file"),
                                    "page": page.get_by_test_id("stMainBlockContainer").inner_text()}
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=30)
        args.invalid.unlink(missing_ok=True)
    (OUT / "capture_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(f"Screenshots in {OUT / 'images'}, log in {OUT / 'capture_log.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
