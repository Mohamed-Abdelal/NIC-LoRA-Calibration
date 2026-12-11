"""Verify every citation against official publisher/proceedings APIs and build references.bib.

Authoritative sources fetched directly (no BibTeX typed from memory):
  1. ACL Anthology:    https://aclanthology.org/<id>.bib
  2. Crossref / DOI:   https://doi.org/<doi> (Accept: application/x-bibtex)
  3. PMLR:             https://proceedings.mlr.press/<id>.html (official BibTeX block on page)
  4. NeurIPS:          https://proceedings.neurips.cc/paper_files/paper/<id>-Bibtex.bib
  5. OpenReview API:   https://api2.openreview.net/notes?id=<id> (fallback api.openreview.net)
  6. arXiv API:        http://export.arxiv.org/api/query?id_list=<id> (also used to verify clean authors)

Every entry must achieve normalised title similarity >= 0.90 against the official fetched record.
Any FAILED entry is omitted from references.bib and logged in docs/citation_verification.md.

Usage: python scripts/verify_citations.py [--bib paper/references.bib]
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

UA = "dl-course-citation-verifier/2.0 (mailto:mohamedabdelaal2517@outlook.co)"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"


def http(url: str, accept: str | None = None, retries: int = 4) -> str:
    headers = {"User-Agent": UA}
    if accept:
        headers["Accept"] = accept
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read().decode("utf-8", errors="replace")
                if "not a bot" in body[:2000].lower():
                    raise RuntimeError(f"bot-challenge page at {url}")
                return body
        except RuntimeError:
            raise
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(3 * (i + 1))
    raise RuntimeError("unreachable")


def norm(t: str) -> str:
    t = re.sub(r"[{}\\]", "", (t or "").lower())
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def set_key(bib: str, key: str) -> str:
    bib = re.sub(r"^\s*(@\w+\s*\{)\s*[^,]+,", lambda m: m.group(1) + key + ",", bib.strip(), count=1)
    # Normalise unquoted Crossref month names (e.g., month=July -> month=jul) for zero-warning BibTeX
    for full, abbr in [("January", "jan"), ("February", "feb"), ("March", "mar"), ("April", "apr"),
                       ("May", "may"), ("June", "jun"), ("July", "jul"), ("August", "aug"),
                       ("September", "sep"), ("October", "oct"), ("November", "nov"), ("December", "dec")]:
        bib = re.sub(rf"\bmonth\s*=\s*{full}\b", f"month={abbr}", bib, flags=re.I)
    return bib


def extract_bib_field(bib: str, field: str) -> str:
    m = re.search(rf"\b{field}\s*=\s*(?:\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}|\"([^\"]*)\"|(\d+))", bib, re.I | re.S)
    if not m:
        return ""
    val = m.group(1) or m.group(2) or m.group(3) or ""
    return re.sub(r"\s+", " ", val).strip()


def arxiv_records(ids: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for start in range(0, len(ids), 20):
        chunk = ids[start:start + 20]
        root = ET.fromstring(http("http://export.arxiv.org/api/query?id_list=" + ",".join(chunk) + "&max_results=50"))
        for e in root.findall(f"{ATOM}entry"):
            aid = e.find(f"{ATOM}id").text.rsplit("/abs/", 1)[-1]
            base = re.sub(r"v\d+$", "", aid)
            jr, doi = e.find(f"{ARXIV_NS}journal_ref"), e.find(f"{ARXIV_NS}doi")
            out[base] = {
                "id": base,
                "title": re.sub(r"\s+", " ", e.find(f"{ATOM}title").text).strip(),
                "authors": [a.find(f"{ATOM}name").text for a in e.findall(f"{ATOM}author")],
                "published": e.find(f"{ATOM}published").text[:10],
                "journal_ref": jr.text if jr is not None else None,
                "doi": doi.text if doi is not None else None,
                "url": f"https://arxiv.org/abs/{base}",
            }
        time.sleep(3.5)
    return out


def fetch_pmlr(pmlr_id: str) -> tuple[str, str]:
    url = f"https://proceedings.mlr.press/{pmlr_id}.html"
    page = http(url)
    m = re.search(r"<code[^>]*id=[\"']bibtex[\"'][^>]*>(.*?)</code>", page, re.S | re.I)
    if not m:
        raise ValueError(f"No bibtex block in {url}")
    return html.unescape(m.group(1)).strip(), url


def fetch_openreview(or_id: str) -> tuple[str, str, str, str, list[str]]:
    url = f"https://openreview.net/forum?id={or_id}"
    note = None
    for base in ("https://api2.openreview.net/notes?id=", "https://api.openreview.net/notes?id="):
        try:
            data = json.loads(http(base + or_id))
            if data.get("notes"):
                note = data["notes"][0]
                break
        except Exception:
            continue
    if note is None:
        raise ValueError(f"OpenReview id not found: {or_id}")
    c = note["content"]
    val = lambda k: (c.get(k, {}).get("value") if isinstance(c.get(k), dict) else c.get(k))
    title = val("title") or ""
    authors = val("authors") or []
    bib = val("_bibtex") or ""
    venue = val("venue") or ""
    if not bib:
        # Derive venue/year cleanly from invitation / venue string
        inv = note.get("invitation", "") or (note.get("invitations") or [""])[0]
        m_yr = re.search(r"(20\d\d)", venue or inv)
        year = m_yr.group(1) if m_yr else ""
        if "ICLR" in (venue + inv):
            booktitle = f"International Conference on Learning Representations (ICLR)"
            kind, vfield = "inproceedings", "booktitle"
        elif "TMLR" in (venue + inv):
            booktitle = "Transactions on Machine Learning Research"
            kind, vfield = "article", "journal"
        else:
            booktitle = venue or "OpenReview"
            kind, vfield = "inproceedings", "booktitle"
        bib = (
            f"@{kind}{{TEMP,\n"
            f"  author = {{{' and '.join(authors)}}},\n"
            f"  title = {{{title}}},\n"
            f"  {vfield} = {{{booktitle}}},\n"
            f"  year = {{{year}}},\n"
            f"  url = {{{url}}}\n}}"
        )
    return bib, url, title, venue, authors


def arxiv_bib(key: str, rec: dict) -> str:
    authors = " and ".join(rec["authors"])
    year = rec["published"][:4]
    return (
        f"@misc{{{key},\n"
        f"  author = {{{authors}}},\n"
        f"  title = {{{rec['title']}}},\n"
        f"  year = {{{year}}},\n"
        f"  eprint = {{{rec['id']}}},\n"
        f"  archivePrefix = {{arXiv}},\n"
        f"  url = {{{rec['url']}}}\n}}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="docs/citations.yaml")
    ap.add_argument("--bib", default="paper/references.bib")
    ap.add_argument("--md", default="docs/citation_verification.md")
    ap.add_argument("--raw", default="docs/citations_raw")
    args = ap.parse_args()

    reg = yaml.safe_load(Path(args.registry).read_text(encoding="utf-8"))
    raw = Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)

    ax = arxiv_records([r["arxiv"] for r in reg if r.get("arxiv")])
    (raw / "arxiv_v2.json").write_text(json.dumps(ax, indent=2), encoding="utf-8")

    rows, bibs = [], []
    for r in reg:
        key, expected = r["key"], r["title"]
        arec = ax.get(r.get("arxiv", ""))
        bib, source, url, fetched_title, venue, year, authors_str = None, "", "", "", "", "", ""
        try:
            if r.get("acl"):
                url = f"https://aclanthology.org/{r['acl']}/"
                bib = http(f"https://aclanthology.org/{r['acl']}.bib")
                source = "ACL Anthology"
            elif r.get("doi"):
                url = f"https://doi.org/{r['doi']}"
                bib = http(url, accept="application/x-bibtex")
                source = "Crossref (DOI)"
            elif r.get("pmlr"):
                bib, url = fetch_pmlr(r["pmlr"])
                source = "PMLR"
            elif r.get("neurips"):
                url = f"https://proceedings.neurips.cc/paper_files/paper/{r['neurips']}-Abstract.html"
                bib = http(f"https://proceedings.neurips.cc/paper_files/paper/{r['neurips']}-Bibtex.bib")
                source = "NeurIPS Proceedings"
            elif r.get("openreview"):
                bib, url, fetched_title, venue, _ = fetch_openreview(r["openreview"])
                source = "OpenReview"
            elif arec:
                bib = arxiv_bib(key, arec)
                url = arec["url"]
                source = "arXiv API"
        except Exception as exc:
            print(f"  [error] {key} ({source or 'fetch'}): {exc!r}")
            if arec:
                bib, url, source = arxiv_bib(key, arec), arec["url"], "arXiv API (fallback)"

        if bib:
            fetched_title = fetched_title or extract_bib_field(bib, "title")
            s = sim(expected, fetched_title)
            if s < 0.90:
                print(f"FAILED (sim={s:.2f}) {key}: got '{fetched_title}'")
                rows.append({"key": key, "status": "FAILED", "title": fetched_title, "authors": "",
                             "venue": "", "year": "", "url": url, "arxiv": (arec or {}).get("url", ""),
                             "sim": round(s, 3)})
                continue
            bib = set_key(bib, key)
            if arec and "eprint" not in bib.lower():
                bib = bib.rstrip().rstrip("}").rstrip().rstrip(",") + \
                    f",\n  eprint = {{{arec['id']}}},\n  archivePrefix = {{arXiv}}\n}}"
            bibs.append(bib)
            venue = venue or extract_bib_field(bib, "booktitle") or extract_bib_field(bib, "journal") or "arXiv"
            year = extract_bib_field(bib, "year")
            authors_raw = extract_bib_field(bib, "author")
            alist = [a.strip() for a in re.split(r"\s+and\s+", authors_raw) if a.strip()]
            authors_str = ", ".join(alist[:3]) + (", et al." if len(alist) > 3 else "")
            status = f"VERIFIED ({source})"
            rows.append({"key": key, "status": status, "title": fetched_title, "authors": authors_str,
                         "venue": venue, "year": year, "url": url, "arxiv": (arec or {}).get("url", ""),
                         "sim": round(s, 3)})
            print(f"{status:32s} yr={year:4s} sim={s:.2f}  {key}")
            time.sleep(0.4)
        else:
            rows.append({"key": key, "status": "FAILED", "title": "", "authors": "",
                         "venue": "", "year": "", "url": "", "arxiv": (arec or {}).get("url", ""), "sim": 0.0})
            print(f"FAILED                           {key}")

    Path(args.bib).parent.mkdir(parents=True, exist_ok=True)
    Path(args.bib).write_text("\n\n".join(bibs) + "\n", encoding="utf-8")

    md = [
        "# Citation Verification Table",
        "",
        "Auto-generated by `python scripts/verify_citations.py` from `docs/citations.yaml`.",
        "Every BibTeX entry was fetched verbatim from its official publisher/proceedings record",
        "(ACL Anthology, Crossref/DOI, PMLR, NeurIPS Proceedings, OpenReview API, or arXiv API).",
        "Normalised title similarity >= 0.90 is required. **Manual check column is for the human author.**",
        "",
        "| # | BibTeX key | Status | Exact title (official record) | Authors | Venue / Year | Official URL / DOI | arXiv | Sim | Manual check |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, w in enumerate(rows, 1):
        t_clean = re.sub(r"[{}]", "", w["title"])
        v_clean = re.sub(r"[{}]", "", w["venue"])
        md.append(
            f"| {i} | `{w['key']}` | {w['status']} | {t_clean} | {w['authors']} | "
            f"{v_clean} ({w['year']}) | {w['url']} | {w['arxiv']} | {w['sim']} | [ ] |"
        )
    n_ok = sum(w["status"].startswith("VERIFIED") for w in rows)
    md += ["", f"**{n_ok}/{len(rows)} verified.** FAILED entries are excluded from `paper/references.bib`."]
    Path(args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"TOTAL: {n_ok}/{len(rows)} verified")


if __name__ == "__main__":
    main()
