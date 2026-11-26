"""Parser spike (task 5.5, design D9): GROBID vs Docling on a few QASPER papers.

Runs in an environment that also has ``docling`` installed (it is not a project
dependency yet), with a GROBID server running, e.g.::

    docker run -d --rm --name grobid-spike -p 8070:8070 grobid/grobid:0.9.1-crf
    python experiments/parser_spike.py --papers 5

Papers are taken from the *validation* split, spread evenly over the sorted ids.
Their arXiv PDFs (latest version) are downloaded to ``cache/pdfs/``. Each parser's
output is mapped into the project's document model with prototype adapters, and
compared with the QASPER full text of the same paper:

* title match and section-heading recall/precision (numbering ignored);
* paragraph boundaries: QASPER paragraphs found intact in one parsed paragraph;
* text recall: QASPER paragraphs locatable anywhere in the parsed text;
* evidence locatable: gold textual evidence locatable in the parsed text;
* noise: parsed paragraphs that are not QASPER body text (headers, footers,
  captions, references, ...), as a share of parsed tokens;
* parse time per paper.

Raw outputs go to ``results/parser_spike/``; the comparison table goes to
``results/tables/parser_spike.json`` and ``.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from sarag.chunking import chunk_document
from sarag.document import Document
from sarag.evaluation import evidence_coverage, normalise_tokens, select_evidence
from sarag.qasper import load_split

GROBID_URL = "http://localhost:8070/api/processFulltextDocument"
TEI = {"tei": "http://www.tei-c.org/ns/1.0"}
USER_AGENT = "sarag-parser-spike/0.1 (academic research script)"
REFERENCE_HEADINGS = {"references", "reference", "bibliography", "literature cited"}
_NUMBERING = re.compile(r"^\s*(?:(?:\d+|[IVXLC]+|[A-Z])(?:\.\d+)*)[.)]?\s+")


# --- data ------------------------------------------------------------------------


def pick_papers(n: int):
    papers = sorted(load_split("validation"), key=lambda p: p.document.id)
    positions = np.linspace(0, len(papers) - 1, n).round().astype(int)
    return [papers[i] for i in positions]


def download_pdf(paper_id: str, pdf_dir: Path) -> Path:
    path = pdf_dir / f"{paper_id}.pdf"
    if path.is_file() and path.stat().st_size > 0:
        return path
    pdf_dir.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        f"https://arxiv.org/pdf/{paper_id}", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{paper_id}: arXiv did not return a PDF")
    path.write_bytes(data)
    time.sleep(3)  # be polite to arXiv
    return path


# --- adapters (prototypes for task 9.1) ---------------------------------------------


def heading_key(text: str) -> str:
    text = _NUMBERING.sub("", text.strip()).rstrip(":").strip()
    return " ".join(normalise_tokens(text))


def _text(element) -> str:
    return re.sub(r"\s+", " ", "".join(element.itertext())).strip()


def grobid_document(pdf: Path, paper_id: str, raw_dir: Path) -> tuple[Document, float]:
    boundary = "----sarag-spike"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"input\"; filename=\"{pdf.name}\"\r\n"
        "Content-Type: application/pdf\r\n\r\n"
    ).encode() + pdf.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        GROBID_URL, data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        xml = response.read()
    seconds = time.perf_counter() - started
    (raw_dir / f"{paper_id}.grobid.tei.xml").write_bytes(xml)

    root = ET.fromstring(xml)
    title_el = root.find(".//tei:teiHeader//tei:titleStmt/tei:title", TEI)
    title = _text(title_el) if title_el is not None else ""
    sections: list[tuple[str, list[str]]] = []
    abstract = [_text(p) for p in root.findall(".//tei:profileDesc/tei:abstract//tei:p", TEI)]
    if abstract:
        sections.append(("Abstract", abstract))
    captions = [_text(f) for f in root.findall(".//tei:body//tei:figure/tei:figDesc", TEI)]
    for div in root.findall(".//tei:text/tei:body/tei:div", TEI):
        head = div.find("tei:head", TEI)
        name = _text(head) if head is not None else ""
        if heading_key(name) in REFERENCE_HEADINGS:
            break
        paragraphs = [_text(p) for p in div.findall("tei:p", TEI)]
        sections.append((name, [p for p in paragraphs if p]))
    doc = Document.build(paper_id, title, sections, captions, source="pdf-parser")
    return doc, seconds


class DoclingParser:
    def __init__(self) -> None:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions()
        options.do_ocr = False  # born-digital arXiv PDFs
        self._converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )

    def parse(self, pdf: Path, paper_id: str, raw_dir: Path) -> tuple[Document, float]:
        from docling_core.types.doc import DocItemLabel

        started = time.perf_counter()
        result = self._converter.convert(str(pdf))
        seconds = time.perf_counter() - started
        doc = result.document
        (raw_dir / f"{paper_id}.docling.json").write_text(
            json.dumps(doc.export_to_dict(), ensure_ascii=False), encoding="utf-8"
        )

        title, captions = "", []
        sections: list[tuple[str, list[str]]] = [("", [])]  # preamble before the first heading
        body_labels = {DocItemLabel.TEXT, DocItemLabel.PARAGRAPH, DocItemLabel.LIST_ITEM}
        for item, _level in doc.iterate_items():
            label = getattr(item, "label", None)
            text = re.sub(r"\s+", " ", getattr(item, "text", "") or "").strip()
            if not text:
                continue
            if label == DocItemLabel.TITLE and not title:
                title = text
            elif label == DocItemLabel.SECTION_HEADER:
                if heading_key(text) in REFERENCE_HEADINGS:
                    break
                sections.append((text, []))
            elif label == DocItemLabel.CAPTION:
                captions.append(text)
            elif label in body_labels:
                sections[-1][1].append(text)
        if not title and len(sections) > 1 and heading_key(sections[1][0]) != "abstract":
            # Docling labels the paper title as a section header; the block under it
            # (authors, affiliations, e-mails) is front matter, not body text.
            title = sections[1][0]
            del sections[1]
        if not sections[0][1]:
            sections = sections[1:]
        return Document.build(paper_id, title, sections, captions, source="pdf-parser"), seconds


# --- comparison --------------------------------------------------------------------


def compare(reference: Document, parsed: Document, evidence: list[str]) -> dict:
    ref_paragraphs = [p.text for p in reference.paragraphs()]
    parsed_paragraphs = [p.text for p in parsed.paragraphs()]

    ref_heads = {heading_key(s.name.split(":::")[-1]) for s in reference.sections[1:] if s.name.strip()}
    ref_heads.discard("")
    parsed_heads = {heading_key(s.name) for s in parsed.sections if s.name.strip()}
    parsed_heads.discard("")
    parsed_heads.discard("abstract")
    found = ref_heads & parsed_heads

    intact = [max((evidence_coverage(t, [q]) for q in parsed_paragraphs), default=0.0) >= 0.8
              for t in ref_paragraphs]
    locatable = [evidence_coverage(t, parsed_paragraphs) >= 0.5 for t in ref_paragraphs]
    ev_locatable = [evidence_coverage(e, parsed_paragraphs) >= 0.5 for e in evidence]

    noise_tokens = total_tokens = 0
    noise_examples = []
    for text in parsed_paragraphs:
        n = len(normalise_tokens(text))
        total_tokens += n
        if evidence_coverage(text, ref_paragraphs) < 0.5:
            noise_tokens += n
            noise_examples.append(text[:100])

    chunks = {s: len(chunk_document(parsed, s, None)) for s in ("F", "SEC+H")}
    return {
        "title_match": " ".join(normalise_tokens(parsed.title)) == " ".join(normalise_tokens(reference.title)),
        "qasper_sections": len(ref_heads),
        "parsed_sections": len(parsed_heads),
        "heading_recall": len(found) / len(ref_heads) if ref_heads else None,
        "heading_precision": len(found) / len(parsed_heads) if parsed_heads else None,
        "missed_headings": sorted(ref_heads - parsed_heads),
        "extra_headings": sorted(parsed_heads - ref_heads),
        "qasper_paragraphs": len(ref_paragraphs),
        "parsed_paragraphs": len(parsed_paragraphs),
        "paragraphs_intact": float(np.mean(intact)) if intact else None,
        "text_recall": float(np.mean(locatable)) if locatable else None,
        "evidence_entries": len(evidence),
        "evidence_locatable": float(np.mean(ev_locatable)) if ev_locatable else None,
        "noise_token_share": noise_tokens / total_tokens if total_tokens else None,
        "chunks": chunks,
        "noise_examples": noise_examples,
    }


def paper_evidence(paper) -> list[str]:
    entries = []
    for q in paper.questions:
        selected = select_evidence(q, paper.document)
        for a in selected.annotators:
            entries.extend(a.evidence)
    return list(dict.fromkeys(entries))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--papers", type=int, default=5)
    parser.add_argument("--pdf-dir", type=Path, default=Path("cache/pdfs"))
    parser.add_argument("--raw-dir", type=Path, default=Path("results/parser_spike"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/parser_spike"))
    args = parser.parse_args(argv)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    papers = pick_papers(args.papers)
    docling = DoclingParser()
    started = time.perf_counter()
    warm_pdf = download_pdf(papers[0].document.id, args.pdf_dir)
    docling.parse(warm_pdf, "warmup", args.raw_dir)  # model loading is not counted per paper
    warmup_seconds = time.perf_counter() - started

    rows = []
    for paper in papers:
        pid = paper.document.id
        row = {"paper_id": pid, "title": paper.document.title}
        try:
            pdf = download_pdf(pid, args.pdf_dir)
        except Exception as exc:  # noqa: BLE001 - record and continue
            rows.append({**row, "download_error": str(exc)})
            continue
        evidence = paper_evidence(paper)
        for name, parse in (("grobid", lambda: grobid_document(pdf, pid, args.raw_dir)),
                            ("docling", lambda: docling.parse(pdf, pid, args.raw_dir))):
            try:
                doc, seconds = parse()
                row[name] = {"seconds": round(seconds, 1), **compare(paper.document, doc, evidence)}
            except Exception as exc:  # noqa: BLE001
                row[name] = {"error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        print(pid, {k: {m: v.get(m) for m in ("seconds", "heading_recall", "paragraphs_intact",
                                               "evidence_locatable", "noise_token_share")}
                        for k, v in row.items() if k in ("grobid", "docling")})

    metrics = ["seconds", "heading_recall", "heading_precision", "paragraphs_intact", "text_recall",
               "evidence_locatable", "noise_token_share"]
    means = {}
    for name in ("grobid", "docling"):
        ok = [r[name] for r in rows if isinstance(r.get(name), dict) and "error" not in r[name]]
        means[name] = {m: float(np.mean([v[m] for v in ok if v[m] is not None])) for m in metrics} if ok else {}
        means[name]["title_match"] = sum(v["title_match"] for v in ok)
        means[name]["papers"] = len(ok)
    # Noise samples quote paper text (including author e-mails), so they stay in the
    # git-ignored raw directory and are left out of the tracked table.
    examples = {}
    for r in rows:
        for name in ("grobid", "docling"):
            if isinstance(r.get(name), dict) and "noise_examples" in r[name]:
                examples[f"{r['paper_id']}/{name}"] = r[name].pop("noise_examples")
    (args.raw_dir / "noise_examples.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report = {"papers": rows, "means": means, "docling_warmup_seconds": round(warmup_seconds, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    lines = ["| Metric | GROBID | Docling |", "|---|---:|---:|"]
    for m in metrics + ["title_match", "papers"]:
        g, d = means["grobid"].get(m), means["docling"].get(m)
        fmt = (lambda x: f"{x:.3f}" if isinstance(x, float) else str(x))
        lines.append(f"| {m} | {fmt(g)} | {fmt(d)} |")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"docling warm-up (model load + first parse): {warmup_seconds:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
