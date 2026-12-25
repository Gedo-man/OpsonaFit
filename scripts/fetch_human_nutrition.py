"""Download *Human Nutrition: 2020 Edition* (University of Hawai'i at Mānoa)
and write it as one row per section to data/raw/human_nutrition.jsonl.

The book is published on Pressbooks, which offers its chapters as JSON, so no
page scraping is needed. Each section keeps its own license: most are
CC BY-NC-SA 4.0 and a few are CC BY 4.0. Figures, captions, footnote marks and
the References list at the end of a section are dropped; tables are kept as
"cell | cell" lines. The appendices (reference tables) are left out.

    python scripts/fetch_human_nutrition.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOOK = "https://pressbooks.oer.hawaii.edu/humannutrition2"
API = f"{BOOK}/wp-json"
SOURCE_TITLE = "Human Nutrition: 2020 Edition"
LICENSES = {
    "cc-by": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "cc-by-nc-sa": ("CC BY-NC-SA 4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
}
SKIP_PARTS = {"Appendices"}
MIN_CHARS = 400
DROP_TAGS = {"figure", "figcaption", "script", "style", "sup", "svg", "iframe", "video", "template"}
# Glossary pop-ups, footnotes and end-of-section exercises are not book prose.
DROP_CLASSES = re.compile(r"\b(glossary|footnotes|exercises|screen-reader-text)\b")
VOID_TAGS = {"area", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "div", "section", "blockquote", "br"}
END_HEADINGS = re.compile(r"^(references|resources|sources|works cited)$", re.I)


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "opsonafit-corpus/1.0"})
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.load(res)


class _Text(HTMLParser):
    """HTML to plain text: blocks become lines, table rows become 'a | b' lines."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.buf: list[str] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.skip = 0
        self.open: list[bool] = []  # per open element: does it start a dropped region?
        self.heading = False
        self.stopped = False

    def _flush(self) -> None:
        text = " ".join("".join(self.buf).split())
        self.buf = []
        if not text:
            return
        if self.heading and END_HEADINGS.match(text):
            self.stopped = True
            return
        if self.heading and not text.endswith((".", "?", "!", ":")):
            text += "."
        self.lines.append(text)

    def handle_starttag(self, tag, attrs):
        if self.stopped or tag in VOID_TAGS and tag != "br":
            return
        drop = tag in DROP_TAGS or bool(DROP_CLASSES.search(dict(attrs).get("class") or ""))
        if tag != "br":
            self.open.append(drop)
        if drop:
            self.skip += 1
        elif self.skip:
            return
        elif tag == "tr":
            self._flush()
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag in BLOCK_TAGS:
            self._flush()
            self.heading = tag.startswith("h") and len(tag) == 2

    def handle_endtag(self, tag):
        if self.stopped or tag in VOID_TAGS:
            return
        dropped = self.open.pop() if self.open else False
        if dropped:
            self.skip = max(0, self.skip - 1)
        elif self.skip:
            return
        elif tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            cells = [c for c in self.row if c]
            if cells:
                self.lines.append(" | ".join(cells) + ".")
            self.row = None
        elif tag in BLOCK_TAGS:
            self._flush()
            self.heading = False

    def handle_data(self, data):
        if self.skip or self.stopped:
            return
        (self.cell if self.cell is not None else self.buf).append(data)

    def text(self) -> str:
        self._flush()
        return " ".join(self.lines)


def html_to_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    parser.close()
    return unescape(parser.text())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def fetch_rows() -> list[dict]:
    parts = {
        p["id"]: unescape(p["title"]["rendered"])
        for p in get_json(f"{API}/pressbooks/v2/parts?per_page=100")
    }
    licenses = {}
    chapters = []
    for page in (1, 2, 3):
        batch = get_json(f"{API}/pressbooks/v2/chapters?per_page=100&page={page}")
        chapters += batch
        if len(batch) < 100:
            break
    rows = []
    for ch in sorted(
        chapters,
        key=lambda c: (list(parts).index(c["part"]) if c["part"] in parts else 99, c["menu_order"]),
    ):
        part = parts.get(ch["part"], "")
        if part in SKIP_PARTS:
            continue
        lic_id = (ch.get("license") or [None])[0]
        if lic_id not in licenses:
            licenses[lic_id] = get_json(f"{API}/wp/v2/license/{lic_id}")["slug"] if lic_id else ""
        if licenses[lic_id] not in LICENSES:
            print(f"skip (license {licenses[lic_id]!r}): {ch['link']}", file=sys.stderr)
            continue
        license_name, license_url = LICENSES[licenses[lic_id]]
        section = unescape(ch["title"]["rendered"])
        chapter_name = re.sub(r"^Chapter \d+\.\s*", "", part)
        title = f"{chapter_name}: {section}" if section.lower() == "introduction" else section
        text = html_to_text(ch["content"]["rendered"])
        if len(text) < MIN_CHARS:
            continue
        rows.append(
            {
                "id": f"hn-{slug(ch['slug'])}",
                "title": title,
                "chapter": part,
                "url": ch["link"],
                "text": text,
                "source_title": SOURCE_TITLE,
                "source_url": f"{BOOK}/",
                "license": license_name,
                "license_url": license_url,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "human_nutrition.jsonl")
    args = parser.parse_args(argv)
    rows = fetch_rows()
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    words = sum(len(r["text"].split()) for r in rows)
    print(f"Wrote {len(rows)} sections, {words:,} words, to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
