"""Vérifie un fichier de questions : JSON valide, champs présents, ids uniques, sections existantes.

Usage : python eval/check_questions.py [eval/questions/questions_v2.jsonl]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = {"id", "question", "type", "sources", "reponse"}


def check(path):
    sections = set()
    with open(ROOT / "data" / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            sections.add(f"{c['source']}#{c['section']}")

    errors, ids = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                q = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"ligne {n} : JSON invalide ({e})")
                continue
            missing = FIELDS - q.keys()
            if missing:
                errors.append(f"ligne {n} : champs manquants {sorted(missing)}")
            if q.get("id") in ids:
                errors.append(f"ligne {n} : id en double {q.get('id')}")
            ids.add(q.get("id"))
            # un piège n'a pas de source, toute autre question en a au moins une
            if (q.get("type") == "piege") != (q.get("sources") == []):
                errors.append(f"ligne {n} : {q.get('id')} type/sources incohérents")
            for s in q.get("sources", []):
                if s not in sections:
                    errors.append(f"ligne {n} : {q.get('id')} section introuvable : {s}")
    return len(ids), errors


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "eval" / "questions" / "questions_v2.jsonl"
    n, errors = check(path)
    for e in errors:
        print(e)
    print(f"{n} questions, {len(errors)} erreur(s)")
    sys.exit(1 if errors else 0)
