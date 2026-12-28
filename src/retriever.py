"""Vector embedding + index FAISS.

Construire l'index (une fois, ou quand les chunks changent) :
    python src/retriever.py --build
Tester une question :
    python src/retriever.py "comment gérer des classes déséquilibrées ?"
"""
import argparse
import json
import textwrap
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = ROOT / "data" / "chunks.jsonl"
INDEX_DIR = ROOT / "data" / "index"
MODEL_NAME = "BAAI/bge-m3"

# Certains modèles attendent un préfixe différent pour la question et le passage.
PREFIXES = {
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
}


def load_chunks():
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def index_path(model_name):
    return INDEX_DIR / model_name.replace("/", "__")


def build_index(model_name=MODEL_NAME, batch_size=32):
    chunks = load_chunks()
    _, p_prefix = PREFIXES.get(model_name, ("", ""))
    # Le titre de section est ajouté au texte encodé : il donne du contexte au chunk.
    texts = [f"{p_prefix}{c['section']}\n{c['text']}" for c in chunks]

    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)

    # Vecteurs normalisés + produit scalaire = similarité cosinus.
    # IndexFlatIP = recherche exacte, largement assez rapide pour ~1 000 chunks.
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype(np.float32))

    out = index_path(model_name)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    (out / "ids.json").write_text(json.dumps([c["id"] for c in chunks]))
    print(f"{index.ntotal} vecteurs de dim {emb.shape[1]} -> {out}")


class Retriever:
    def __init__(self, model_name=MODEL_NAME):
        self.model_name = model_name
        self.q_prefix, _ = PREFIXES.get(model_name, ("", ""))
        self.model = SentenceTransformer(model_name)
        folder = index_path(model_name)
        self.index = faiss.read_index(str(folder / "index.faiss"))
        by_id = {c["id"]: c for c in load_chunks()}
        self.chunks = [by_id[i] for i in json.loads((folder / "ids.json").read_text())]

    def search(self, query, k=20):
        q = self.model.encode([self.q_prefix + query], normalize_embeddings=True,
                              convert_to_numpy=True).astype(np.float32)
        scores, idx = self.index.search(q, k)
        return [{**self.chunks[i], "score": float(s)}
                for s, i in zip(scores[0], idx[0]) if i != -1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    if args.build:
        build_index(args.model)
    if args.query:
        for r in Retriever(args.model).search(args.query, args.k):
            print(f"{r['score']:.3f}  {r['source']}  |  {r['section']}")
            body = r["text"].removeprefix(r["section"])  # le chunk commence par le titre
            print(f"       {textwrap.shorten(body, 300, placeholder=' …')}\n")
