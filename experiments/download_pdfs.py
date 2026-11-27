"""Download arXiv PDFs for the RQ4 paper subset (task 9.2, design D10).

Usage::

    python experiments/download_pdfs.py                # 100 test papers
    python experiments/download_pdfs.py --papers 60

The subset is ``--papers`` QASPER papers of ``--split``, spread evenly over the
sorted paper ids (the same rule as the parser spike), so it covers the whole id
range (2014-2020) and is reproducible. QASPER ids are arXiv ids; the latest arXiv
version of each PDF is downloaded to ``cache/pdfs/<id>.pdf`` (git-ignored), with
a pause between requests. A file counts as downloaded when it starts with a PDF
header and PyMuPDF can open it.

The manifest (``results/tables/rq4_subset.json``) lists the selection rule, the
downloaded ids with their size and SHA-256, and the failed ids with the error.
The RQ4 runs read their paper list from it. Rerunning skips files already on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np

from sarag.parsing import ParseError, open_pdf
from sarag.qasper import SPLITS, load_split

ARXIV_PDF_URL = "https://arxiv.org/pdf/{id}"
USER_AGENT = "sarag-rq4/0.1 (academic research script)"
PAUSE_SECONDS = 3.0
RETRIES = 2


def select_papers(split: str, n: int) -> list[str]:
    """``n`` paper ids spread evenly over the sorted ids of ``split``."""
    ids = sorted(p.document.id for p in load_split(split))
    if n >= len(ids):
        return ids
    positions = np.linspace(0, len(ids) - 1, n).round().astype(int)
    return [ids[i] for i in positions]


def check_pdf(data: bytes, paper_id: str) -> None:
    pdf = open_pdf(data, f"{paper_id}.pdf")  # raises ParseError if unreadable
    pdf.close()


def fetch(paper_id: str) -> bytes:
    request = urllib.request.Request(ARXIV_PDF_URL.format(id=paper_id),
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def download(paper_id: str, pdf_dir: Path) -> tuple[dict, bool]:
    """Manifest entry for one paper, and whether a request was made."""
    path = pdf_dir / f"{paper_id}.pdf"
    requested = False
    if path.is_file() and path.stat().st_size > 0:
        data = path.read_bytes()
    else:
        last_error: Exception | None = None
        data = b""
        for attempt in range(RETRIES + 1):
            if attempt:
                time.sleep(PAUSE_SECONDS * 2 * attempt)
            requested = True
            try:
                data = fetch(paper_id)
                last_error = None
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code == 404:
                    break  # not on arXiv; retrying will not help
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
        if last_error is not None:
            raise RuntimeError(f"{type(last_error).__name__}: {last_error}")
        check_pdf(data, paper_id)
        pdf_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    check_pdf(data, paper_id)
    return {"id": paper_id, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}, requested


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", default="test", choices=SPLITS)
    parser.add_argument("--papers", type=int, default=100)
    parser.add_argument("--pdf-dir", type=Path, default=Path("cache/pdfs"))
    parser.add_argument("--manifest", type=Path, default=Path("results/tables/rq4_subset.json"))
    args = parser.parse_args(argv)

    ids = select_papers(args.split, args.papers)
    downloaded, failed = [], []
    for n, paper_id in enumerate(ids, start=1):
        try:
            entry, requested = download(paper_id, args.pdf_dir)
            downloaded.append(entry)
            status = "downloaded" if requested else "on disk"
        except (RuntimeError, ParseError) as exc:
            failed.append({"id": paper_id, "error": str(exc)})
            requested, status = True, f"FAILED ({exc})"
        print(f"[{n}/{len(ids)}] {paper_id}: {status}", flush=True)
        if requested and n < len(ids):
            time.sleep(PAUSE_SECONDS)  # be polite to arXiv

    manifest = {
        "task": "9.2 (RQ4 paper subset)",
        "split": args.split,
        "selection": f"{len(ids)} papers spread evenly over the sorted {args.split} paper ids "
                     "(numpy.linspace positions, rounded)",
        "source": "latest arXiv version, " + ARXIV_PDF_URL,
        "date": date.today().isoformat(),
        "requested": len(ids),
        "downloaded_count": len(downloaded),
        "failed_count": len(failed),
        "downloaded": downloaded,
        "failed": failed,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(downloaded)} downloaded, {len(failed)} failed; manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
