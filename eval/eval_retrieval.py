"""Évaluation du retrieval seul : recall@k et MRR sur eval/questions/questions.jsonl.

    python eval/eval_retrieval.py
    python eval/eval_retrieval.py --model BAAI/bge-m3
    python eval/eval_retrieval.py --sections   # utilise eval/questions/questions_section.jsonl
    python eval/eval_retrieval.py --sections eval/questions/questions_section_verifie.jsonl

Une question est « trouvée » au rang r si un chunk de l'un de ses fichiers
sources apparaît en position r. Avec --sections, il faut la bonne section
(« fichier.rst#Titre de section »), pas seulement le bon fichier. Les pièges (sources vides) sont ignorés ici :
ils serviront à évaluer la génération (« je ne sais pas »).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # retriever.py lives in src/
from retriever import MODEL_NAME, Retriever

QUESTIONS_FILE = ROOT / "eval" / "questions" / "questions.jsonl"
SECTIONS_FILE = ROOT / "eval" / "questions" / "questions_section.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
KS = (1, 5, 10, 20)


def key(r, sections):
    return f"{r['source']}#{r['section']}" if sections else r["source"]


def first_hit_rank(results, sources, sections=False):
    for rank, r in enumerate(results, start=1):
        if key(r, sections) in sources:
            return rank
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--sections", nargs="?", const=SECTIONS_FILE, type=Path, metavar="FICHIER",
                    help="évaluer au niveau section (par défaut eval/questions/questions_section.jsonl)")
    args = ap.parse_args()

    with (args.sections or QUESTIONS_FILE).open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    questions = [q for q in questions if q.get("sources")]

    retriever = Retriever(args.model)
    rows, t0 = [], time.perf_counter()
    for q in questions:
        results = retriever.search(q["question"], k=max(KS))
        rank = first_hit_rank(results, set(q["sources"]), args.sections)
        rows.append({"id": q["id"], "question": q["question"], "rank": rank,
                     "top3": [key(r, args.sections) for r in results[:3]]})
    latency_ms = (time.perf_counter() - t0) / len(questions) * 1000

    n = len(rows)
    metrics = {f"recall@{k}": sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in KS}
    metrics["MRR"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    metrics["latence_ms"] = latency_ms

    level = "section" if args.sections else "fichier"
    print(f"\nModèle : {args.model}  ({n} questions, niveau {level})")
    for name, value in metrics.items():
        print(f"  {name:<11} {value:.2f}" if name != "latence_ms" else f"  {name:<11} {value:.0f} ms")

    misses = [r for r in rows if not r["rank"] or r["rank"] > 5]
    if misses:
        print("\nQuestions ratées dans le top 5 (à analyser) :")
        for r in misses:
            print(f"  [{r['id']}] rang={r['rank']}  {r['question']}\n      top3 = {r['top3']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"__{args.sections.stem}" if args.sections else ""
    out = RESULTS_DIR / f"retrieval__{args.model.replace('/', '__')}{suffix}.json"
    out.write_text(json.dumps({"model": args.model, "level": level, "metrics": metrics, "rows": rows},
                              ensure_ascii=False, indent=2))
    print(f"\nRésultats détaillés -> {out}")


if __name__ == "__main__":
    main()
