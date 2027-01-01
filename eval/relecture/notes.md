# Notes d'évaluation

## Règles de labellisation (relecture du 28/12/2026)

Une section est un label valable si elle contient la réponse, avec ces précisions :

1. **Si la question nomme un modèle ou un outil, la section doit porter sur lui.** Une section générale sur le même thème ne suffit pas.
2. **Question de choix** (« lequel utiliser ? », « dois-je… ? ») : la section doit aider à choisir, pas seulement décrire une option.
3. **Question de différence** (« quelle différence entre A et B ? ») : une section qui décrit l'un des deux suffit.

Détail des verdicts : `eval/relecture/relecture_labels.jsonl`. Labels relus : `eval/questions/questions_section_relu.jsonl`.

## Sections écartées de justesse

Ces sections n'ont pas été retenues comme labels, mais la décision était serrée :

- q08 : `linear_model.rst#Binary Case`
- q11 : l'introduction de `preprocessing.rst` (`Preprocessing data`)
- q19 : l'introduction de `tree.rst` (`Decision Trees`)
- q25 : `decomposition.rst#Incremental PCA`
- q28 : `sgd.rst#Classification`

## Questions v2 (q29 à q40)

Fichier : `eval/questions/questions_v2.jsonl`. Il contient les 28 questions relues, inchangées, puis 12 nouvelles questions : 7 difficiles (q29 à q35) et 5 pièges (q36 à q40). Un piège n'a pas de section : la réponse attendue est que la doc ne répond pas.

- Les idées des nouvelles questions viennent en majorité de moi. Je les ai formulées avec Claude.
- q37 a été proposée par Claude.
- Les sections des labels ont été proposées par Claude.
- La réponse attendue de q31 se déduit du code de la section (`fit`, puis `transform`) : la doc ne dit pas en toutes lettres que `fit` ne modifie pas les données.

### Sections écartées de justesse (v2)

- q29 : `neural_networks_supervised.rst#Algorithms` (décrit les solvers, sans conseil)
- q29 : `learning_curve.rst#Learning curve` (courbe selon la taille du jeu, pas selon l'entraînement)
- q33 : `multiclass.rst#Multiclass classification` (ne parle pas de l'encodage)
- q34 : `metrics.rst#Chi-squared kernel` (le noyau, pas le test)
- q35 : `outlier_detection.rst#Outlier Detection` (définition seulement)
- q35 : `clustering.rst#DBSCAN` (marque des outliers, mais c'est un outil de clustering)
- q35 : `covariance.rst#Robust Covariance Estimation` (ne dit pas comment faire)

## Règle de choix du modèle : e5-base ou bge-m3 (écrite avant toute mesure de bge-m3)

bge-m3 remplace e5-base si, sur les 35 questions avec réponse de `eval/questions/questions_v2.jsonl`, les deux conditions sont remplies :

1. Il a une bonne section dans le top 20 pour plus de questions qu'e5-base (référence : 29/35).
2. Son MRR est au moins égal à celui d'e5-base (référence : 0,655, comparé sans arrondi).

Sinon, on garde e5-base.

Limite : le même jeu sert à choisir le modèle et à l'évaluer. Le score du modèle retenu peut donc être un peu optimiste.

### Décision (28/12/2026) : bge-m3 remplace e5-base

Les deux conditions sont remplies : 33/35 contre 29/35 dans le top 20, MRR de 0,699 contre 0,655.

- Top 20 : 4 gains (q29, q32, q34, q35) et 0 perte. Test des signes bilatéral : p = 0,125, donc non significatif.
- Latence environ 3 fois plus élevée (`eval/results/latence__questions_v2.json`).
- q30 et q33 sont toujours hors du top 20.
