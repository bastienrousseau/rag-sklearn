"""Taille des chunks en tokens, telle que le modèle d'embedding la voit.

    python eval/token_stats.py
    python eval/token_stats.py --model BAAI/bge-m3

Compte exactement le texte encodé par build_index (préfixe + section + texte,
tokens spéciaux compris) et signale les chunks qui dépassent la limite du modèle
(ceux-là sont tronqués en silence à l'encodage).
"""
import argparse
import statistics
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # retriever.py lives in src/
from retriever import MODEL_NAME, PREFIXES, load_chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    args = ap.parse_args()

    model = SentenceTransformer(args.model)
    tok, limit = model.tokenizer, model.max_seq_length
    _, p_prefix = PREFIXES.get(args.model, ("", ""))

    chunks = load_chunks()
    sizes = []
    for c in chunks:
        text = f"{p_prefix}{c['section']}\n{c['text']}"
        n = len(tok(text, add_special_tokens=True, truncation=False)["input_ids"])
        sizes.append((n, len(c["text"]), c))

    tokens = sorted(s[0] for s in sizes)
    chars_per_token = sum(s[1] for s in sizes) / sum(tokens)
    p95 = tokens[int(0.95 * (len(tokens) - 1))]
    over = [s for s in sizes if s[0] > limit]

    print(f"Modèle : {args.model}  (limite {limit} tokens)")
    print(f"{len(tokens)} chunks")
    print(f"  min {tokens[0]} | médiane {statistics.median(tokens):.0f} | "
          f"moyenne {statistics.mean(tokens):.0f} | p95 {p95} | max {tokens[-1]}")
    print(f"  {chars_per_token:.1f} caractères par token en moyenne")
    print(f"  {len(over)} chunks au-dessus de {limit} tokens "
          f"({100 * len(over) / len(tokens):.1f} %) -> tronqués")

    print("\n5 plus longs :")
    for n, _, c in sorted(sizes, key=lambda s: s[0], reverse=True)[:5]:
        print(f"  {n:>4} tokens  {c['source']}  |  {c['section']}")


if __name__ == "__main__":
    main()