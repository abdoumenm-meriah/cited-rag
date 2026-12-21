"""Download National Archives transcripts and preserve normalized paragraph offsets."""

import hashlib
import json
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

PAGES = {
    "constitution-transcript": (2, 88),
    "bill-of-rights-transcript": (23, 33),
    "amendments-11-27": (4, 74),
}


def extract(slug, html):
    url = "https://www.archives.gov/founding-docs/" + slug
    soup = BeautifulSoup(html, "html.parser")
    first, end = PAGES[slug]
    paragraphs = soup.select("#block-system-main p")
    if (
        len(paragraphs)
        != {
            "constitution-transcript": 105,
            "bill-of-rights-transcript": 37,
            "amendments-11-27": 75,
        }[slug]
    ):
        raise ValueError(f"{url} changed. Check paragraph boundaries.")
    for i, p in enumerate(paragraphs[first:end], first):
        text = " ".join(p.get_text(" ", strip=True).split())
        if not text or text.startswith(
            ("Passed by", "Originally proposed", "Note:", "Back to")
        ):
            continue
        yield {"id": f"{slug}-{i:03d}", "url": url, "text": text}


def main():
    folder = Path("data")
    folder.mkdir(exist_ok=True)
    records = []
    for slug in PAGES:
        response = httpx.get(
            "https://www.archives.gov/founding-docs/" + slug,
            timeout=40,
            follow_redirects=True,
        )
        response.raise_for_status()
        records.extend(extract(slug, response.content))
    payload = "".join(
        json.dumps(r, ensure_ascii=False) + "\n" for r in records
    ).encode()
    (folder / "corpus.jsonl").write_bytes(payload)
    print(len(records), "paragraphs, SHA256", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
