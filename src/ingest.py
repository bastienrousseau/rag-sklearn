"""Split data/raw/*.rst into chunks and write them to data/chunks.jsonl.

Each chunk stays inside one section and is prefixed with that section's title,
so retrieval keeps the context. Run: python src/ingest.py
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "chunks.jsonl"
MAX_CHARS = 1000  # roughly 300-400 tokens

UNDERLINE = re.compile(r"^([=\-~^\"*+#`'])\1{2,}\s*$")


def split_sections(text):
    """Yield (title, body) pairs, cutting at RST headings."""
    lines = text.splitlines()
    title, body = "", []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and not UNDERLINE.match(line) and UNDERLINE.match(nxt):
            if body and body[-1].strip() and UNDERLINE.match(body[-1]):
                body.pop()  # overline of an over+underlined title
            yield title, "\n".join(body)
            title, body = line.strip(), []
            i += 2
            continue
        body.append(line)
        i += 1
    yield title, "\n".join(body)


def pack(paragraphs, max_chars):
    """Group paragraphs into chunks of at most max_chars (long ones are cut)."""
    chunk = ""
    for para in paragraphs:
        while len(para) > max_chars:
            if chunk:
                yield chunk
                chunk = ""
            yield para[:max_chars]
            para = para[max_chars:]
        if chunk and len(chunk) + len(para) + 2 > max_chars:
            yield chunk
            chunk = ""
        chunk = f"{chunk}\n\n{para}" if chunk else para
    if chunk:
        yield chunk


def chunk_file(path):
    for title, body in split_sections(path.read_text(encoding="utf-8")):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        # drop RST labels like ".. _impute:" that carry no content
        paragraphs = [p for p in paragraphs if not re.fullmatch(r"\.\. _[^:]+:", p)]
        for text in pack(paragraphs, MAX_CHARS):
            yield {"section": title, "text": f"{title}\n\n{text}" if title else text}


def main():
    count = 0
    with OUT_FILE.open("w", encoding="utf-8") as out:
        for path in sorted(RAW_DIR.glob("*.rst")):
            for n, chunk in enumerate(chunk_file(path)):
                record = {"id": f"{path.stem}-{n:03d}", "source": path.name, **chunk}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    print(f"Wrote {count} chunks to {OUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
