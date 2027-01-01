"""Affiche, pour chaque question pas trouvée au rang 1, les 3 premiers chunks récupérés.

    python eval/inspect_misses.py
    python eval/inspect_misses.py --model BAAI/bge-m3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # retriever.py lives in src/
from retriever import MODEL_NAME, ROOT, Retriever

QUESTIONS_FILE = ROOT / "eval" / "questions" / "questions.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--chars", type=int, default=300, help="caractères affichés par chunk")
    args = ap.parse_args()

    with QUESTIONS_FILE.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    retriever = Retriever(args.model)

    for q in questions:
        if not q.get("sources"):
            continue
        results = retriever.search(q["question"], k=20)
        rank = next((i for i, r in enumerate(results, 1) if r["source"] in q["sources"]), None)
        if rank == 1:
            continue

        print("=" * 80)
        print(f"[{q['id']}] {q['question']}")
        print(f"attendu : {q['sources']}   ->   trouvé au rang {rank}")
        print(f"corrigé : {q.get('reponse', '')}")
        for i, r in enumerate(results[:3], 1):
            ok = "✓" if r["source"] in q["sources"] else "✗"
            text = r["text"][: args.chars].replace("\n", " ")
            print(f"\n  {i}. {ok} {r['score']:.3f}  {r['source']}  |  {r['section']}")
            print(f"     {text}…")
        print()


if __name__ == "__main__":
    main()