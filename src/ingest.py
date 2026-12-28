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

# Blocks dropped with their indented body: images, citations, reference dropdowns.
DROP_BLOCK = re.compile(r"^\s*\.\. (figure::|image::|\|[^|]+\| image::|\[[^\]]+\]|dropdown:: References)")
# Rubrics followed by an unindented list of references or example links.
DROP_RUBRIC = re.compile(r"^\s*\.\. rubric:: (References|Examples)\s*$")
ROLE = re.compile(r":(?:[a-z]+:)?[a-z]+:`([^`]+)`")
CITATION_REF = re.compile(r"\s?\[[^\]\s]+\]_")


def indent(line):
    return len(line) - len(line.lstrip())


def role_text(match):
    """:class:`~sklearn.svm.SVC` -> SVC, :ref:`Imputation <impute>` -> Imputation."""
    content = match.group(1)
    if content.startswith("sphx_glr"):
        return ""  # link to a gallery example, no text worth keeping
    label = re.match(r"(.*?)\s*<[^>]*>$", content, re.S)
    if label and label.group(1):
        return label.group(1)
    return content.split(".")[-1] if content.startswith("~") else content


def clean(text):
    """Remove bibliography, example lists and images; turn Sphinx roles into plain text."""
    lines, out, i = text.splitlines(), [], 0
    image_subs = set()
    while i < len(lines):
        line = lines[i]
        if DROP_BLOCK.match(line):
            sub = re.match(r"^\s*\.\. (\|[^|]+\|) image::", line)
            if sub:
                image_subs.add(sub.group(1))
            base = indent(line)
            i += 1
            while i < len(lines) and (not lines[i].strip() or indent(lines[i]) > base):
                i += 1
            continue
        if DROP_RUBRIC.match(line):
            i += 1
            # skip the list/citations that follow, stop at the next normal paragraph
            while i < len(lines) and (
                not lines[i].strip()
                or indent(lines[i]) > 0
                or re.match(r"([*-] |\.\. \[)", lines[i])
            ):
                i += 1
            continue
        out.append(line)
        i += 1
    text = "\n".join(out)
    for sub in image_subs:
        text = text.replace(sub, "")
    text = ROLE.sub(role_text, text)
    return CITATION_REF.sub("", text)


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
    for title, body in split_sections(clean(path.read_text(encoding="utf-8"))):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        # drop RST labels like ".. _impute:" that carry no content
        paragraphs = [p for p in paragraphs if not re.fullmatch(r"\.\. _[^:]+:", p)]
        for text in pack(paragraphs, MAX_CHARS):
            yield {"section": title, "text": f"{title}\n\n{text}" if title else text}


def main():
    paths = sorted(RAW_DIR.glob("*.rst"))
    if not paths:  # don't overwrite chunks.jsonl with an empty file
        raise SystemExit(f"No .rst files in {RAW_DIR.relative_to(ROOT)}: copy scikit-learn/doc/modules/*.rst there first.")
    count = 0
    with OUT_FILE.open("w", encoding="utf-8") as out:
        for path in paths:
            for n, chunk in enumerate(chunk_file(path)):
                record = {"id": f"{path.stem}-{n:03d}", "source": path.name, **chunk}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    print(f"Wrote {count} chunks to {OUT_FILE.relative_to(ROOT)}")


def _self_check():
    sample = """Intro uses :class:`~sklearn.svm.SVC` and :ref:`Imputation <impute>` [1]_.

.. figure:: img.png
   :align: center

.. rubric:: Examples

* :ref:`sphx_glr_auto_examples_x.py`

Kept paragraph.

.. rubric:: References

.. [1] Some paper.
   Journal, 2020.
"""
    cleaned = clean(sample)
    assert cleaned.startswith("Intro uses SVC and Imputation."), cleaned
    assert "Kept paragraph." in cleaned
    for gone in ("figure", "rubric", "sphx_glr", "Some paper", "[1]", ":ref:"):
        assert gone not in cleaned, (gone, cleaned)


if __name__ == "__main__":
    _self_check()
    main()
