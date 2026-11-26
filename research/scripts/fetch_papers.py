#!/usr/bin/env python3
"""Fetch authoritative paper metadata, abstracts, and BibTeX from the arXiv API.

Usage:
    python3 research/scripts/fetch_papers.py
    python3 research/scripts/fetch_papers.py --download-pdfs
"""
import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
ROOT = Path(__file__).resolve().parents[2]
PAPER_LIST = ROOT / "research/papers/paper_list.json"
META_OUT = ROOT / "research/papers/papers_metadata.json"
BIB_OUT = ROOT / "research/papers/bibliography.bib"
PDF_DIR = ROOT / "research/papers/pdfs"


def _fetch_xml(url: str) -> ET.Element:
    req = urllib.request.Request(url, headers={"User-Agent": "sms-pocket-parser-research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return ET.fromstring(resp.read())


def _parse_entry(entry: ET.Element) -> dict:
    raw_id = (entry.findtext("atom:id", "", ATOM_NS) or "").strip()
    arxiv_id = raw_id.rsplit("/abs/", 1)[-1]
    arxiv_id_clean = re.sub(r"v\d+$", "", arxiv_id)
    title = " ".join((entry.findtext("atom:title", "", ATOM_NS) or "").split())
    summary = " ".join((entry.findtext("atom:summary", "", ATOM_NS) or "").split())
    published = (entry.findtext("atom:published", "", ATOM_NS) or "")[:10]
    authors = [
        " ".join((a.findtext("atom:name", "", ATOM_NS) or "").split())
        for a in entry.findall("atom:author", ATOM_NS)
    ]
    categories = [c.attrib.get("term", "") for c in entry.findall("atom:category", ATOM_NS)]
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id_clean}.pdf"
    abs_url = f"https://arxiv.org/abs/{arxiv_id_clean}"
    return {
        "arxiv_id": arxiv_id_clean,
        "title": title,
        "authors": authors,
        "published": published,
        "year": published[:4],
        "categories": categories,
        "abstract": summary,
        "abs_url": abs_url,
        "pdf_url": pdf_url,
    }


def fetch_by_ids(ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    url = f"https://export.arxiv.org/api/query?id_list={','.join(ids)}&max_results={len(ids)}"
    root = _fetch_xml(url)
    out = {}
    for entry in root.findall("atom:entry", ATOM_NS):
        p = _parse_entry(entry)
        out[p["arxiv_id"]] = p
    return out


def fetch_by_title(title_query: str) -> dict | None:
    q = urllib.parse.quote(f'ti:"{title_query}"')
    url = f"https://export.arxiv.org/api/query?search_query={q}&max_results=3"
    root = _fetch_xml(url)
    entries = root.findall("atom:entry", ATOM_NS)
    if not entries:
        q2 = urllib.parse.quote(f"all:{title_query}")
        url = f"https://export.arxiv.org/api/query?search_query={q2}&max_results=3"
        root = _fetch_xml(url)
        entries = root.findall("atom:entry", ATOM_NS)
    if not entries:
        return None
    return _parse_entry(entries[0])


def to_bibtex(key: str, p: dict) -> str:
    authors = " and ".join(p["authors"])
    title = p["title"].replace("{", "\\{").replace("}", "\\}")
    return (
        f"@article{{{key},\n"
        f"  title={{{{{title}}}}},\n"
        f"  author={{{authors}}},\n"
        f"  journal={{arXiv preprint arXiv:{p['arxiv_id']}}},\n"
        f"  year={{{p['year']}}},\n"
        f"  url={{{p['abs_url']}}}\n"
        f"}}\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-pdfs", action="store_true", help="Download PDFs into research/papers/pdfs/")
    args = ap.parse_args()

    specs = json.loads(PAPER_LIST.read_text(encoding="utf-8"))
    id_specs = [s for s in specs if "arxiv_id" in s]
    q_specs = [s for s in specs if "arxiv_id" not in s and "title_query" in s]

    print(f"Fetching {len(id_specs)} papers by arXiv ID...")
    by_id = fetch_by_ids([s["arxiv_id"] for s in id_specs])

    results = []
    missing = []
    for s in id_specs:
        p = by_id.get(s["arxiv_id"])
        if p:
            results.append({"key": s["key"], "category": s["category"], "note": s["note"], **p})
        else:
            missing.append(s["key"])

    for s in q_specs:
        time.sleep(1.0)
        print(f"Searching arXiv by title: {s['title_query']!r}...")
        p = fetch_by_title(s["title_query"])
        if p:
            results.append({"key": s["key"], "category": s["category"], "note": s["note"], **p})
        else:
            missing.append(s["key"])

    META_OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    BIB_OUT.write_text("\n".join(to_bibtex(p["key"], p) for p in results), encoding="utf-8")
    print(f"Saved {len(results)} papers -> {META_OUT.relative_to(ROOT)} and {BIB_OUT.relative_to(ROOT)}")
    if missing:
        print("Missing:", missing)

    if args.download_pdfs:
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        for p in results:
            dst = PDF_DIR / f"{p['key']}_{p['arxiv_id'].replace('/', '_')}.pdf"
            if dst.exists():
                continue
            print(f"Downloading {p['pdf_url']} -> {dst.name}")
            req = urllib.request.Request(p["pdf_url"], headers={"User-Agent": "sms-pocket-parser-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dst.write_bytes(resp.read())
            time.sleep(1.0)


if __name__ == "__main__":
    main()
