# rag-sklearn

Assistant RAG sur la documentation de scikit-learn : recherche sémantique en français ou en anglais, utilisable depuis Claude via un serveur MCP.

## En bref

- Pose une question en langage courant, en français ou en anglais : Claude cherche dans la doc scikit-learn et répond en citant ses sources.
- **Recherche : la bonne section est dans les 5 premiers résultats pour 29 questions sur 35.**
- **Apport de Claude :** deux questions difficiles, absentes des 20 premiers résultats avec la recherche seule, ont été résolues quand Claude a reformulé la requête.
- **Limite connue :** face à une question hors sujet, Claude répond parfois sans consulter la doc.

## Exemple

Réponse réelle de Claude, raccourcie ([...] = coupe).

**Je fais de la classification multiclasse, est-ce que je dois encoder mes classes en one-hot ?**

> **Non, pas avec scikit-learn.** Passez directement un vecteur 1D d'étiquettes, même sous forme de chaînes de caractères : [...]
>
> - **Multiclasse pris en charge nativement :** tous les classifieurs de scikit-learn gèrent le multiclasse sans configuration particulière (`multiclass.rst › Multiclass classification`).
> - [...]
> - **One-hot de la cible :** `LabelBinarizer` n'est pas nécessaire si l'estimateur prend déjà en charge le multiclasse (`preprocessing_targets.rst › LabelBinarizer`).
>
> [...]

## Comment ça marche

```mermaid
flowchart LR
    A["doc scikit-learn"] --> B["passages"] --> D["index FAISS<br/>(bge-m3)"]
    Q["question"] --> C["Claude"] -->|requête en anglais| M["outil MCP"] --> D
    D --> E["passages trouvés"] --> R["réponse citée,<br/>rédigée par Claude"]
```

Code : `src/ingest.py` (découpage), `src/retriever.py` (recherche), `src/mcp_server.py` (outil pour Claude).

## Installation

Testé avec Python 3.11.

```bash
git clone https://github.com/bastienrousseau/rag-sklearn.git
cd rag-sklearn
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Compter **environ 4,5 Go** de téléchargement au premier lancement (modèle `BAAI/bge-m3`).

Chercher sans Claude :

```bash
python src/retriever.py "comment gérer des classes déséquilibrées ?"
```

## Utiliser avec Claude

Ajouter ce serveur à la configuration de Claude Desktop (sur Mac : `~/Library/Application Support/Claude/claude_desktop_config.json`), avec le chemin absolu du dépôt :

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

Lancer une première recherche en ligne de commande pour télécharger le modèle, puis quitter complètement Claude Desktop et le rouvrir.

## Résultats

### Recherche seule

Nombre de questions avec une bonne section à chaque seuil :

| Questions | Modèle | Rang 1 | Top 5 | Top 10 | Top 20 | MRR |
|---|---|---|---|---|---|---|
| **35 avec réponse** | e5-base | 20 | 27 | 28 | 29 | 0,655 |
| | **bge-m3** | 20 | 29 | 31 | 33 | 0,699 |
| 28 questions de base | e5-base | 20 | 26 | 27 | 28 | 0,812 |
| | **bge-m3** | 19 | 26 | 28 | 28 | 0,806 |
| 7 difficiles | e5-base | 0 | 1 | 1 | 1 | 0,029 |
| | **bge-m3** | 1 | 3 | 3 | 5 | 0,269 |

MRR : moyenne de 1/rang de la première bonne section.

**Choix : bge-m3**, selon une règle écrite avant la mesure. Il trouve 4 questions de plus dans le top 20 et n'en perd aucune, mais ce gain n'est pas statistiquement significatif (test des signes, p = 0,125). Il est environ 3 fois plus lent.

### Avec Claude

9 questions, posées une seule fois, chacune dans une session neuve :

| Questions | Résultat |
|---|---|
| **4 difficiles** : réseau qui n'apprend pas, features sans information, one-hot en multiclasse, valeurs aberrantes | 4 sur 4 citent une section attendue ; réponses et citations jugées justes |
| **5 pièges**, sans réponse dans la doc | 1 refus clair (import qui plante), 1 partiel (scikit-learn ou Seaborn), 3 réponses sans appel à l'outil (Hausdorff, loss Dice et Top-K, DICOM) |

- « Features sans information » et « one-hot en multiclasse » étaient hors du top 20 en recherche directe. Claude connaît déjà scikit-learn, ce qui l'aide à reformuler.
- Aucune source inventée : toutes les sections citées viennent de l'outil.
- Les verdicts sont les miens, donnés après avoir vu l'avis de Claude ([fiche de relecture](eval/relecture/mcp_review.md)).

Labels, diagnostic de langue, sources des chiffres et limites détaillées : **[eval/METHODE.md](eval/METHODE.md)**.

## Limites

- **Petit test** : 35 questions pour la recherche ; 9 avec Claude, en un seul passage.
- **Même jeu pour choisir le modèle et l'évaluer** : le score de bge-m3 peut être un peu optimiste.
- **Labels proposés par Claude**, puis relus par moi seul.
- **Claude décide lui-même d'appeler l'outil ou non** : sa description ne peut pas l'y forcer.

## Prochaine étape

Reranker (cross-encoder) sur le top 20.

## Licences

- Mon code : MIT (`LICENSE`).
- `data/chunks.jsonl` contient du texte de la documentation de scikit-learn, sous BSD-3 (`LICENSE-scikit-learn`), [commit `dd34850`](https://github.com/scikit-learn/scikit-learn/tree/dd348501a4d85c390e6ff7134bfb8d41e893e2de).

## Part de Claude

J'ai utilisé Claude Code (Anthropic) comme assistant : écriture d'une grande partie du code, relecture, vérification des commandes, rédaction de ce README.

- **28 questions de base** : j'en ai écrit environ 5, Claude a écrit les autres. Il a proposé les labels, que j'ai relus un par un ; il a aussi cherché, par mots-clés, d'autres sections valables, et donné son avis sur 15 labels.
- **12 nouvelles questions** (difficiles et pièges) : les idées viennent en majorité de moi, et je les ai formulées avec Claude. Il a aussi proposé les sections et rédigé les réponses attendues, que j'ai validées avant toute mesure.
