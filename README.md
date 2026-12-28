# rag-sklearn

Recherche sémantique dans la documentation de scikit-learn, en français ou en anglais.

## Problème et objectif

La documentation de scikit-learn est longue, en anglais, et les mots d'une question ne sont pas toujours ceux de la doc (« classes déséquilibrées » contre *unbalanced problems*). L'objectif : pour une question, retrouver la bonne **section** de la doc, puis exposer cette recherche à Claude via un serveur MCP pour qu'il réponde en citant ses sources.

## Pipeline actuel

```mermaid
flowchart LR
    A[".rst de la doc<br/>scikit-learn"] --> B["chunks<br/>une section, titre en tête"]
    B --> C["embeddings<br/>multilingual-e5-base"]
    C --> D["index FAISS"]
    Q["question"] --> C2["embedding<br/>de la question"] --> D
    D --> E["top k passages"]
```

- `src/ingest.py` : découpe les `.rst` en chunks qui restent dans une section, retire le bruit (figures, citations, listes de références et d'exemples, rôles RST).
- `src/retriever.py` : encode les chunks avec `intfloat/multilingual-e5-base`, construit l'index FAISS, cherche les k plus proches.
- `eval/eval_retrieval.py` : mesure recall@k et MRR sur un jeu de questions annotées avec les sections attendues.

## Installation

Testé avec Python 3.11.

```bash
git clone https://github.com/bastienrousseau/rag-sklearn.git
cd rag-sklearn
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Les chunks et l'index FAISS sont versionnés : rien à reconstruire pour chercher. Le modèle d'embedding est téléchargé depuis Hugging Face au premier lancement.

## Utilisation

```bash
# chercher
python src/retriever.py "comment gérer des classes déséquilibrées ?"
python src/retriever.py "how to scale data with outliers?" -k 10

# évaluer au niveau section (labels relus)
python eval/eval_retrieval.py --sections eval/questions_section_relu.jsonl
```

Reconstruire depuis la doc (facultatif) : copier les `.rst` de `doc/modules/` de scikit-learn (commit ci-dessous) dans `data/raw/`, puis :

```bash
python src/ingest.py
python src/retriever.py --build
```

## Résultats

28 questions (français et anglais), chacune annotée avec la ou les sections qui contiennent la réponse. Modèle `intfloat/multilingual-e5-base`, index FAISS, top 20.

**Labels** : proposés par Claude, relus par moi. J'ai relu chaque label sans afficher les rangs ni le top 3, en lisant le texte de la section, avec l'avis de Claude sur 15 questions. Claude a ensuite cherché d'autres sections valables, par mots-clés ; il connaissait alors les premiers résultats. J'ai validé chacun de ses ajouts. La relecture a changé les labels de 10 questions sur 28 (détail dans « Limites »).

| Niveau | Labels | Rang 1 | Top 5 | Top 10 | Top 20 | MRR |
|---|---|---|---|---|---|---|
| Section | relus | 20/28 (71 %) | 26/28 (93 %) | 27/28 (96 %) | 28/28 (100 %) | 0,81 |
| Section | avant relecture | 18/28 (64 %) | 23/28 (82 %) | 26/28 (93 %) | 28/28 (100 %) | 0,72 |
| Fichier | avant relecture | 26/28 (93 %) | 28/28 (100 %) | 28/28 (100 %) | 28/28 (100 %) | 0,96 |

**La hausse entre les deux lignes « section » vient des labels, pas du moteur.** Le modèle, l'index et les chunks sont les mêmes ; seule la définition de « bonne réponse » a changé.

Latence moyenne de la recherche : 45 ms par question, mesurée sur mon Mac ; elle varie d'un lancement à l'autre.

Sources, dans `eval/results/` :
- section, labels relus : `retrieval__intfloat__multilingual-e5-base__questions_section_relu.json` ;
- section, avant relecture : `retrieval__intfloat__multilingual-e5-base__questions_section_verifie.json` ;
- fichier : `retrieval__intfloat__multilingual-e5-base.json`.

**Métriques**
- **recall@k** : part des questions dont **au moins une** bonne section est dans les k premiers résultats.
- **MRR** : moyenne de 1/rang de la première bonne section (0 si elle n'est pas dans le top 20).

**Lecture** : la bonne section est toujours dans le top 20, mais pas toujours en tête. C'est l'ordre qui pèche, d'où l'idée d'un reranker.

## Ce que j'ai appris

- **Un benchmark par fichier sature vite.** Au niveau fichier, le bon fichier est dans le top 5 pour 28 questions sur 28 : impossible de comparer deux systèmes. Évaluer au niveau section rend l'écart visible (26/28 dans le top 5, labels relus).
- **Nettoyer l'ingestion : un gain non concluant.** Figures, citations et listes de liens prenaient de la place dans les chunks sans rien apporter au sens. Je les ai retirées, et chaque chunk reste maintenant dans une seule section, titre en tête. Gain mesuré au niveau fichier : 25/28 au rang 1 avant (commit `6fbe611`), 26/28 après (`28b31ce`). Une question sur 28 : trop peu pour conclure.

## Limites

- 28 questions seulement : environ 5 écrites par moi, les autres par Claude.
- Labels proposés par Claude et relus par une seule personne (moi).
- Pas encore de question piège (réponse absente de la doc).
- La relecture a eu lieu **après** les premières mesures. Les rangs étaient masqués pendant la relecture, mais j'en connaissais déjà certains. Tout ajout de section peut donc favoriser le système. Labels changés pour 10 questions (détail dans `eval/relecture_labels.jsonl`) :

  | Question | Changement | Rang avant → après |
  |---|---|---|
  | q16 | + `impute.rst#Imputation of missing values` | 6 → 2 |
  | q17 | + `cross_validation.rst#Cross validation of time series data` (section parente, élargie après avoir vu le résultat) | 10 → 1 |
  | q18 | + `svm.rst#Tips on Practical Use` | 16 → 1 |
  | q23 | − `calibration.rst#Calibrating a classifier`, + `classification_threshold.rst#Tuning the decision threshold for class prediction` | 5 → 1 |
  | q25 | − `Scaling data with outliers` (ajoutée le 13/12 après avoir vu un résultat), − `Standardization…` (ne disent pas s'il faut standardiser avant une PCA) | 1 → 2 |
  | q10, q26, q27 | une section ajoutée chacune | inchangé |
  | q22, q24 | une section retirée chacune | inchangé |

- Règles de labellisation et sections écartées de justesse : `eval/notes.md`.
- 3 paires de questions se recoupent : q15/q22, q13/q21, q07/q25. Elles comptent comme 6 questions mais testent surtout 3 sujets.
- L'éval vérifie que la bonne **section** est retrouvée, pas le passage exact qui contient la réponse.
- `compose.rst` contient deux sections « Usage » (Pipeline et FeatureUnion), que l'ingestion confond. Vérifié pour q13 et q21 : le chunk compté juste vient bien de la section Pipeline.
- Les listes générées par Sphinx (tableaux d'API, listes automatiques) sont absentes du corpus : une question dont la réponse n'est que là ne peut pas être retrouvée.
- Un seul modèle testé ; latence mesurée sur une seule machine.

## En cours

- Questions difficiles et questions pièges.
- Reranker (cross-encoder) sur le top 20.
- Serveur MCP pour interroger la doc depuis Claude.

## Corpus

Documentation de scikit-learn (`doc/modules/*.rst`), licence BSD-3, commit [`dd348501a4d85c390e6ff7134bfb8d41e893e2de`](https://github.com/scikit-learn/scikit-learn/tree/dd348501a4d85c390e6ff7134bfb8d41e893e2de).

## Part de Claude

J'ai utilisé Claude Code (Anthropic) comme assistant : écriture et relecture d'une partie du code, vérification des commandes, rédaction de ce README. Claude a écrit la plupart des questions de test (j'en ai écrit environ 5) et proposé les labels, que j'ai relus un par un ; il a aussi cherché, par mots-clés, d'autres sections valables, et donné son avis sur 15 labels.
