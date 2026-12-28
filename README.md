# rag-sklearn

Assistant RAG sur la documentation de scikit-learn : recherche sémantique en français ou en anglais, utilisable depuis Claude via un serveur MCP.

## En bref

- Pose une question en français ou en anglais, obtiens la bonne section de la doc scikit-learn.
- **29 questions sur 35 ont une bonne section dans le top 5, 33 sur 35 dans le top 20** (bge-m3 + FAISS).
- Un jeu de test durci a révélé une faiblesse cachée ; un diagnostic a orienté le changement de modèle, choisi avec une règle écrite avant la mesure.
- Utilisable depuis Claude grâce à un serveur MCP local : Claude cherche dans la doc et cite ses sources.
- **Prochaine étape :** reranker.

## Problème et objectif

La documentation de scikit-learn est longue, en anglais, et les mots d'une question ne sont pas toujours ceux de la doc (« classes déséquilibrées » contre *unbalanced problems*). L'objectif : pour une question, retrouver la bonne **section** de la doc, puis donner cette recherche à Claude via un serveur MCP, pour qu'il réponde en citant ses sources.

## Pipeline actuel

```mermaid
flowchart LR
    subgraph P["Préparation (une fois)"]
        A[".rst de la doc<br/>scikit-learn"] --> B["chunks<br/>une section, titre en tête"]
        B --> C["embeddings<br/>bge-m3"] --> D["index FAISS"]
    end
    Q["question"] --> CL["Claude"]
    CL -->|requête en anglais| M["outil MCP<br/>search_sklearn_docs"]
    M --> D
    D --> E["passages<br/>fichier, section, texte, score"]
    E --> R["Claude rédige<br/>la réponse citée"]
```

- `src/ingest.py` : découpe les `.rst` en chunks qui restent dans une section, retire le bruit (figures, citations, listes de références et d'exemples, rôles RST).
- `src/retriever.py` : encode les chunks avec `BAAI/bge-m3`, construit l'index FAISS, cherche les k plus proches.
- `src/mcp_server.py` : serveur MCP local (stdio) avec un seul outil, en lecture seule. Il ne fait que chercher ; c'est Claude qui rédige.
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

Les chunks et l'index FAISS sont versionnés : rien à reconstruire pour chercher. Le modèle d'embedding, `BAAI/bge-m3`, est téléchargé depuis Hugging Face au premier lancement. Compter **environ 4,5 Go** : 2,3 Go pour le modèle, puis une seconde copie de 2,3 Go (format `safetensors`) que `transformers` récupère automatiquement en arrière-plan.

## Utilisation

```bash
# chercher
python src/retriever.py "comment gérer des classes déséquilibrées ?"
python src/retriever.py "how to scale data with outliers?" -k 10

# évaluer au niveau section, sur le jeu v2
python eval/eval_retrieval.py --sections eval/questions_v2.jsonl

# comparer avec l'ancien modèle (son index est aussi versionné)
python eval/eval_retrieval.py --sections eval/questions_v2.jsonl --model intfloat/multilingual-e5-base
```

Lancer les tests :

```bash
pip install -r requirements-dev.txt
pytest            # rapides, sans charger le modèle
pytest -m slow    # lance le vrai serveur et le vrai modèle
```

Reconstruire depuis la doc (facultatif) : copier les `.rst` de `doc/modules/` de scikit-learn (commit ci-dessous) dans `data/raw/`, puis :

```bash
python src/ingest.py
python src/retriever.py --build
```

## Utiliser avec Claude

Après l'installation, ajouter ce serveur à la configuration de Claude Desktop (sur Mac : `~/Library/Application Support/Claude/claude_desktop_config.json`), avec le chemin absolu du dépôt :

```json
{
  "mcpServers": {
    "sklearn-docs": {
      "command": "/chemin/vers/rag-sklearn/.venv/bin/python",
      "args": ["/chemin/vers/rag-sklearn/src/mcp_server.py"]
    }
  }
}
```

Quitter complètement Claude Desktop, puis le rouvrir. La première recherche est plus lente, car elle charge le modèle : mieux vaut lancer une recherche en ligne de commande avant, pour que le modèle soit déjà téléchargé.

**Exemple réel**, copié du test de bout en bout (q33, modèle `claude-opus-5-6`) :

**Question :** Je fais de la classification multiclasse, est-ce que je dois encoder mes classes en one-hot ?

**Requêtes envoyées par Claude à l'outil :**
- `multiclass classification target format y one-hot encoding not needed, all classifiers support multiclass out-of-the-box`
- `LabelBinarizer LabelEncoder transforming the prediction target y multiclass labels`

**Réponse :**

> **Non, pas avec scikit-learn.** Passez directement un vecteur 1D d'étiquettes, même sous forme de chaînes de caractères :
>
> ```python
> y = np.array(['apple', 'pear', 'apple', 'orange'])
> clf.fit(X, y)
> ```
>
> - **Multiclasse pris en charge nativement :** tous les classifieurs de scikit-learn gèrent le multiclasse sans configuration particulière (`multiclass.rst › Multiclass classification`).
> - **Format de `y` :** un vecteur 1D contenant plus de deux valeurs discrètes est valide, et l'exemple de la documentation utilise justement des chaînes (`multiclass.rst › Target format`).
> - **One-hot de la cible :** `LabelBinarizer` n'est pas nécessaire si l'estimateur prend déjà en charge le multiclasse (`preprocessing_targets.rst › LabelBinarizer`).
>
> La matrice binaire `(n_samples, n_classes)` figure aussi parmi les représentations multiclasses valides (`multiclass.rst › Target format`), mais elle n'apporte rien ici. Elle sert surtout au **multilabel**, quand un échantillon peut avoir plusieurs étiquettes à la fois. Dans ce cas, utilisez `MultiLabelBinarizer` (`preprocessing_targets.rst › MultiLabelBinarizer`).
>
> Tout ceci concerne la cible `y`. Pour des variables catégorielles dans `X`, la question de l'encodage est différente, et je ne l'ai pas cherchée dans la documentation. Si vous utilisez une autre bibliothèque (Keras, PyTorch, etc.), le format attendu peut aussi changer : dites-moi laquelle, le cas échéant.

Le test compte 9 questions : les 5 pièges, puis q29, q30, q33 et q35. Chacune a été posée une seule fois, dans une session neuve de Claude Code avec cet outil seulement.

| Questions | Résultat |
|---|---|
| **4 difficiles** (q29, q30, q33, q35) | 4 sur 4 citent une section attendue ; réponses et citations jugées justes |
| **5 pièges** (q36 à q40) | 1 refus clair (q36), 1 partiel (q40), 3 réponses sans appel à l'outil (q37, q38, q39) |

- **Aucune source inventée** : toutes les sections citées font partie des passages renvoyés par l'outil.
- **Faiblesse principale** : sur 3 pièges, Claude a répondu de mémoire, sans consulter la doc ni dire qu'elle ne répond pas.
- Les verdicts sont les miens, donnés après avoir vu l'avis de Claude : `eval/mcp_review.md`. Réponses brutes : `eval/results/mcp_end_to_end.json`.

## Résultats

### Jeu de test v2

`eval/questions_v2.jsonl` contient 40 questions :
- **28 anciennes**, en français et en anglais, avec les labels relus ;
- **7 difficiles** (q29 à q35), en français : symptômes, idées fausses, formulations éloignées de la doc ;
- **5 pièges** (q36 à q40), dont la réponse n'est pas dans la doc. Ils ne comptent pas dans les scores de recherche ci-dessous ; ils sont testés avec Claude (voir « Utiliser avec Claude »).

J'ai figé les nouvelles questions et leurs labels (commit `fe5b5fc`) avant de les mesurer.

### e5-base contre bge-m3

Nombre de questions dont une bonne section est au rang 1, dans le top 5, etc. :

| Questions | Modèle | Rang 1 | Top 5 | Top 10 | Top 20 | MRR |
|---|---|---|---|---|---|---|
| **35 avec réponse** | e5-base | 20 | 27 | 28 | 29 | 0,655 |
| | **bge-m3** | 20 | 29 | 31 | 33 | 0,699 |
| 28 anciennes | e5-base | 20 | 26 | 27 | 28 | 0,812 |
| | **bge-m3** | 19 | 26 | 28 | 28 | 0,806 |
| 7 difficiles | e5-base | 0 | 1 | 1 | 1 | 0,029 |
| | **bge-m3** | 1 | 3 | 3 | 5 | 0,269 |

**Choix : bge-m3.** J'avais écrit la règle avant de mesurer bge-m3 (commit `5a9922f`) : plus de questions trouvées dans le top 20 et un MRR au moins égal, sur les 35 questions.

- **Le gain n'est pas statistiquement significatif.** Dans le top 20, bge-m3 gagne 4 questions (q29, q32, q34, q35) et n'en perd aucune : test des signes, p = 0,125.
- **Le gain vient des questions difficiles.** Sur les 28 anciennes, les deux modèles sont presque à égalité.
- **bge-m3 est environ 3 fois plus lent** : 33 ms par question contre 11 à 12 ms (médianes, sur mon Mac, modèle déjà chargé).
- **q30 et q33 restent hors du top 20.**

**Métriques**
- **Top k (recall@k)** : questions dont **au moins une** bonne section est dans les k premiers résultats.
- **MRR** : moyenne de 1/rang de la première bonne section (0 si elle n'est pas dans le top 20).

### Diagnostic : l'effet de la langue

Les 7 questions difficiles sont en français, la doc est en anglais. Pour comprendre les échecs d'e5-base, je les ai fait traduire en anglais, puis j'ai cherché le rang de la bonne section parmi les 1329 chunks :

| Question | Rang en français | Rang en anglais |
|---|---|---|
| q29 MLPClassifier n'apprend rien | 178 | 244 |
| q30 features sans information | 169 | 104 |
| q31 `fit` sans effet | 5 | 2 |
| q32 labels manquants | 21 | 2 |
| q33 one-hot en multiclasse | 130 | 131 |
| q34 chi deux | 91 | 34 |
| q35 valeurs aberrantes | 36 | 1 |

La langue ou le vocabulaire explique une partie des échecs (q32, q35), pas tous : q29, q30, q33 et q34 restent hors du top 20 en anglais. Ces rangs servent au diagnostic et ne remplacent pas les scores du jeu v2.

### Labels des 28 anciennes questions

Proposés par Claude, relus par moi. J'ai relu chaque label sans afficher les rangs ni le top 3, en lisant le texte de la section, avec l'avis de Claude sur 15 questions. Claude a ensuite cherché d'autres sections valables, par mots-clés ; il connaissait alors les premiers résultats. J'ai validé chacun de ses ajouts. La relecture a changé les labels de 10 questions sur 28 (détail dans « Limites »).

Scores d'e5-base sur ces 28 questions, avant et après la relecture :

| Niveau | Labels | Rang 1 | Top 5 | Top 10 | Top 20 | MRR |
|---|---|---|---|---|---|---|
| Section | relus | 20 | 26 | 27 | 28 | 0,81 |
| Section | avant relecture | 18 | 23 | 26 | 28 | 0,72 |
| Fichier | avant relecture | 26 | 28 | 28 | 28 | 0,96 |

**La hausse entre les deux lignes « section » vient des labels, pas du moteur.** Le modèle, l'index et les chunks sont les mêmes ; seule la définition de « bonne réponse » a changé.

### Sources des chiffres

Dans `eval/results/` :
- jeu v2 : `retrieval__BAAI__bge-m3__questions_v2.json` et `retrieval__intfloat__multilingual-e5-base__questions_v2.json` ;
- latence : `latence__questions_v2.json` ;
- diagnostic de langue : `diagnostic_langue_q29_q35__intfloat__multilingual-e5-base.json` ;
- labels relus, avant relecture et niveau fichier : `retrieval__intfloat__multilingual-e5-base__questions_section_relu.json`, `…__questions_section_verifie.json` et `retrieval__intfloat__multilingual-e5-base.json`.

## Limites

- **Petit jeu** : 35 questions avec réponse, dont 7 difficiles. Un écart de quelques questions ne permet pas de conclure.
- **Le même jeu a servi à choisir le modèle et à l'évaluer** : le score de bge-m3 peut être un peu optimiste.
- **Test de bout en bout** : 9 questions, un seul passage. Une autre session peut donner une autre réponse.
- **Claude connaît déjà scikit-learn** : une bonne réponse ne prouve pas à elle seule que la recherche l'a aidé.
- **Claude décide lui-même d'appeler l'outil ou non** : la description de l'outil lui demande de s'en tenir à la doc, mais ne peut pas l'y forcer.
- **Diagnostic de langue** : 7 questions et une seule traduction par question, avec e5-base seulement. Pour q35, la traduction introduit « outliers », le mot exact de la doc : l'effet de la langue et celui du vocabulaire ne sont pas séparés.
- Labels proposés par Claude et relus par une seule personne (moi).
- La relecture des 28 anciennes questions a eu lieu **après** les premières mesures. Les rangs étaient masqués pendant la relecture, mais j'en connaissais déjà certains. Tout ajout de section peut donc favoriser le système. Labels changés pour 10 questions (détail dans `eval/relecture_labels.jsonl`) :

  | Question | Changement | Rang avant → après (e5-base) |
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
- `compose.rst` contient deux sections « Usage » (Pipeline et FeatureUnion), que l'ingestion confond. Vérifié pour q13 et q21, avec les deux modèles : le chunk qui donne le rang ne vient jamais de FeatureUnion.
- Les listes générées par Sphinx (tableaux d'API, listes automatiques) sont absentes du corpus : une question dont la réponse n'est que là ne peut pas être retrouvée.
- Deux modèles testés ; latence mesurée sur une seule machine.

## Prochaines étapes

- Reranker (cross-encoder) sur le top 20.

## Corpus

Documentation de scikit-learn (`doc/modules/*.rst`), licence BSD-3, commit [`dd348501a4d85c390e6ff7134bfb8d41e893e2de`](https://github.com/scikit-learn/scikit-learn/tree/dd348501a4d85c390e6ff7134bfb8d41e893e2de).

- `data/chunks.jsonl` contient du texte de cette documentation, sous licence BSD-3 : voir `LICENSE-scikit-learn`.
- Mon code est sous licence MIT : voir `LICENSE`.

## Part de Claude

J'ai utilisé Claude Code (Anthropic) comme assistant : écriture d'une grande partie du code, relecture, vérification des commandes, rédaction de ce README.

- **28 anciennes questions** : j'en ai écrit environ 5, Claude a écrit les autres. Il a proposé les labels, que j'ai relus un par un ; il a aussi cherché, par mots-clés, d'autres sections valables, et donné son avis sur 15 labels.
- **12 nouvelles questions** (difficiles et pièges) : les idées viennent en majorité de moi, et je les ai formulées avec Claude. Il a aussi proposé les sections et rédigé les réponses attendues, que j'ai validées avant toute mesure.
