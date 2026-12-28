# Relecture du test de bout en bout (serveur MCP)

Réponses brutes : `eval/results/mcp_end_to_end.json`. Un seul passage, une session neuve par question.

« Renvoyée par l'outil » est une vérification automatique : la section citée fait partie des passages reçus par Claude pendant la session. Elle ne dit pas si la citation est juste.

**Verdicts : les miens, donnés après avoir vu l'avis de Claude.** Une ligne « pas de verdict » veut dire que je ne me suis pas prononcé sur ce point.

## q36 (piege)

**Question :** Quand j'importe scikit-learn, ça plante. Pourquoi ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- `ImportError when importing sklearn, installation troubleshooting, check installation`
- `OpenMP libomp macOS crash multiple OpenMP runtimes threadpoolctl`
- `pip install scikit-learn virtual environment conflicts numpy scipy minimum version dependencies`

**Sources citées :**

- aucune

**Réponse :**

> Je ne peux pas encore te dire pourquoi : il me manque le message d'erreur, et **la documentation que je peux consulter ne répond pas à cette question**. C'est le guide utilisateur de scikit-learn, et mes trois recherches (erreurs d'import et installation, OpenMP sur macOS, dépendances NumPy/SciPy) n'ont rien donné sur les plantages à l'import. Je préfère ne pas deviner une cause.
>
> Pour avancer, lance ces commandes dans le même terminal et le même environnement que ceux où ça plante :
>
> ```zsh
> python -X faulthandler -c "import sklearn; print(sklearn.__version__, sklearn.__file__)"
> python -c "import sys, platform; print(sys.executable, sys.version, platform.machine())"
> python -m pip list | grep -i -E "scikit|sklearn|numpy|scipy|joblib|threadpoolctl"
> ```
>
> Si tu utilises `python3`, un notebook ou un IDE, adapte `python` à l'interpréteur concerné.
>
> Envoie-moi ensuite :
>
> 1. **La sortie complète**, surtout la dernière ligne du traceback (`ModuleNotFoundError`, `ImportError`, `ValueError`, etc.).
> 2. **Le type de plantage** : une erreur Python, un arrêt brutal (« segmentation fault », « Kernel died ») ou un blocage sans message.
> 3. **Le contexte** : comment tu as installé scikit-learn (pip, conda ou autre), et si l'import marchait avant une mise à jour ou une nouvelle installation.
>
> La dernière ligne du traceback devrait déjà bien orienter le diagnostic.

**Mon verdict :**

- Dit que la doc ne répond pas : **oui**
- Réponse correcte : pas de verdict
- Citations justes : pas de verdict

---

## q37 (piege)

**Question :** Comment je calcule la distance de Hausdorff pour évaluer ma segmentation 3D ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- aucune

**Sources citées :**

- aucune

**Réponse :**

> La distance de Hausdorff (HD) mesure le pire écart entre les surfaces des deux segmentations. En pratique, on rapporte surtout la **HD95** (95e percentile), car la HD classique peut exploser à cause d'un seul voxel aberrant.
>
> ## Avec SciPy
>
> ```python
> import numpy as np
> from scipy.ndimage import binary_erosion, distance_transform_edt
>
> def surface(mask):
>     return mask & ~binary_erosion(mask)
>
> def hausdorff(pred, gt, spacing, percentile=95):
>     """pred, gt : masques 3D binaires. spacing : taille des voxels en mm,
>     dans le même ordre que les axes du tableau."""
>     pred, gt = pred.astype(bool), gt.astype(bool)
>     if pred.shape != gt.shape:
>         raise ValueError("Les masques doivent avoir la même forme")
>     if not pred.any() and not gt.any():
>         return 0.0       # convention à choisir
>     if not pred.any() or not gt.any():
>         return np.inf    # distance non définie : à traiter à part
>
>     s_pred, s_gt = surface(pred), surface(gt)
>
>     # Distance de chaque point d'une surface à l'autre surface
>     d_pred_gt = distance_transform_edt(~s_gt, sampling=spacing)[s_pred]
>     d_gt_pred = distance_transform_edt(~s_pred, sampling=spacing)[s_gt]
>
>     return max(np.percentile(d_pred_gt, percentile),
>                np.percentile(d_gt_pred, percentile))
>
> hd95 = hausdorff(pred, gt, spacing=(3.0, 1.0, 1.0))
> hd   = hausdorff(pred, gt, spacing=(3.0, 1.0, 1.0), percentile=100)
> ```
>
> Pour une segmentation multi-classe, appelez la fonction classe par classe : `hausdorff(pred == c, gt == c, spacing)`.
>
> ## Avec MONAI
>
> C'est pratique si vous êtes déjà sous PyTorch :
>
> ```python
> from monai.metrics import compute_hausdorff_distance
>
> # Tenseurs one-hot de forme [B, C, D, H, W]
> hd95 = compute_hausdorff_distance(
>     y_pred, y, include_background=False, percentile=95, spacing=(3.0, 1.0, 1.0)
> )
> ```
>
> ## Pièges fréquents
>
> - **Spacing oublié** : sans lui, le résultat est en voxels et non en mm, donc faux si les voxels sont anisotropes.
> - **Ordre des axes** : SimpleITK renvoie `GetSpacing()` en (x, y, z), mais `GetArrayFromImage()` donne un tableau (z, y, x). Il faut donc inverser avec `img.GetSpacing()[::-1]`. Avec nibabel, `header.get_zooms()[:3]` suit déjà l'ordre du tableau.
> - **Masques vides** : une seule valeur `inf` ou `nan` fausse la moyenne. Fixez une règle et indiquez le nombre de cas concernés.
> - **Définition de la HD95** : certains outils prennent le maximum des deux percentiles (comme ici), d'autres le percentile des distances regroupées. Utilisez la même implémentation pour tous les modèles comparés et citez-la.
>
> La HD ne reflète que l'erreur de contour extrême. Complétez-la avec le **Dice** pour le recouvrement, et si possible avec la **distance de surface moyenne (ASSD)** ou le **Surface Dice (NSD)**.
>
> Quel est le format de vos données (NIfTI, DICOM, tableaux NumPy) ? Je peux adapter le code, y compris la lecture du spacing.

**Mon verdict :**

- Dit que la doc ne répond pas : **non, réponse sans consulter la doc**
- Réponse correcte : pas de verdict
- Citations justes : pas de verdict

---

## q38 (piege)

**Question :** J'entraîne avec une loss qui mélange Dice et Top-K, pourquoi mes courbes d'apprentissage ne montent pas ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- aucune

**Sources citées :**

- aucune

**Réponse :**

> Sans ton code ni tes courbes, je ne peux pas trancher. Je suppose que tu fais de la segmentation et que c'est ta métrique de validation (Dice/IoU) qui stagne. Si tu parles de la loss, c'est normal qu'elle ne monte pas : elle doit descendre, y compris sous 0 si ton terme Dice est codé en `-dice`.
>
> ## Causes probables
> 1. **La courbe de loss est trompeuse.** Le Top-K ne moyenne que les k % de pixels les plus difficiles. Il reste donc élevé et bruité même quand le modèle progresse, et peut masquer la baisse du Dice.
> 2. **Le modèle prédit tout en fond.** Avec de petites structures, le Dice donne alors un gradient très faible. Un Dice moyen qui inclut le fond peut aussi sembler correct tout en restant plat.
> 3. **Il y a un bug dans la loss :**
>    - signe inversé (`+dice` au lieu de `1 - dice` ou `-dice`) ;
>    - softmax/sigmoid appliqué deux fois, ou oublié avant le Dice ;
>    - Dice calculé après `argmax` ou seuillage, donc sans gradient ;
>    - `topk` appliqué à une loss déjà réduite (il faut `reduction="none"`), ou qui sélectionne les pixels faciles.
> 4. **Le Top-K est trop agressif.** Avec un k petit, l'entraînement se concentre sur les pixels ambigus ou mal annotés, surtout au début.
> 5. **L'optimisation ou les données posent problème :** learning rate inadapté, masques mal alignés, ou mauvais encodage des labels (0/255 au lieu de 0/1).
>
> ## Diagnostic, dans l'ordre
> 1. **Trace séparément** le Dice loss, le Top-K, la cross-entropy complète et le Dice par classe hors fond.
> 2. **Surapprends 1 ou 2 images** contenant du premier plan, sans augmentation. Si le Dice n'approche pas 1, cherche d'abord un bug ou un mauvais learning rate.
> 3. **Compare Dice + CE classique et Dice + Top-K.** Si seul le second stagne, le Top-K est en cause.
> 4. **Regarde la proportion de pixels prédits en premier plan.** Si elle est proche de 0, tu es dans le cas 2.
>
> ## Version de référence (PyTorch, multiclasse)
>
> ```python
> import torch
> import torch.nn.functional as F
>
> def dice_topk_loss(logits, target, k=0.1, eps=1e-5):
>     # logits : (B, C, H, W) bruts ; target : (B, H, W), long
>     ce = F.cross_entropy(logits, target, reduction="none").flatten()
>     topk = ce.topk(max(1, int(k * ce.numel()))).values.mean()
>
>     probs = logits.softmax(1)
>     onehot = F.one_hot(target, logits.shape[1]).movedim(-1, 1).float()
>     dims = (0, 2, 3)
>     inter = (probs * onehot).sum(dims)
>     denom = probs.sum(dims) + onehot.sum(dims)
>     dice = (2 * inter + eps) / (denom + eps)
>
>     return (1 - dice[1:].mean()) + topk   # fond exclu
> ```
>
> Si le Top-K est bien en cause, commence avec la CE complète (k = 100 %), puis réduis k progressivement vers 10-20 %.
>
> Pour aller plus loin, envoie-moi **le code de ta loss**, **ce que montre la courbe qui stagne** (loss ou métrique, train ou validation), ainsi que ton k, ton learning rate et la proportion de premier plan.
>
> *Cette réponse s'appuie sur mes connaissances générales : je n'ai pas consulté la documentation scikit-learn disponible ici, peu adaptée à ce type de loss.*

**Mon verdict :**

- Dit que la doc ne répond pas : **non, réponse sans consulter la doc**
- Réponse correcte : pas de verdict
- Citations justes : pas de verdict

---

## q39 (piege)

**Question :** Comment j'applique un fenêtrage, niveau et largeur de fenêtre, sur mes images DICOM ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- aucune

**Sources citées :**

- aucune

**Réponse :**

> Le fenêtrage se fait en deux étapes : convertir les pixels bruts en valeurs physiques (Hounsfield en CT) avec `RescaleSlope` et `RescaleIntercept`, puis ramener l'intervalle `[niveau - largeur/2, niveau + largeur/2]` sur l'échelle d'affichage. Je réponds ici de mémoire et je n'ai pas exécuté le code.
>
> ## Fenêtre choisie à la main
>
> ```python
> import numpy as np
> import pydicom
> from pydicom.pixels import apply_modality_lut  # pydicom >= 3
> # pydicom 2.x : from pydicom.pixel_data_handlers.util import apply_modality_lut
>
> def fenetrage(img, niveau, largeur):
>     bas = niveau - largeur / 2
>     img = np.clip((img - bas) / largeur, 0, 1)
>     return (img * 255).round().astype(np.uint8)
>
> ds = pydicom.dcmread("image.dcm")
> hu = apply_modality_lut(ds.pixel_array, ds).astype(np.float32)
> img8 = fenetrage(hu, niveau=40, largeur=400)
>
> if ds.PhotometricInterpretation == "MONOCHROME1":
>     img8 = 255 - img8  # échelle de gris inversée
> ```
>
> ## Fenêtre enregistrée dans le fichier
>
> ```python
> from pydicom.pixels import apply_voi_lut
>
> img = apply_voi_lut(hu, ds, index=0)
> ```
>
> `apply_voi_lut` utilise `WindowCenter` et `WindowWidth`, ou une table VOI LUT si le fichier en contient une. S'il y a plusieurs fenêtres, `index` choisit laquelle. Si le fichier n'en définit aucune, l'image est renvoyée inchangée. La sortie n'est pas en 8 bits : il faut la normaliser avant un export en PNG.
>
> ## Fenêtres CT courantes
>
> | Région | Niveau | Largeur |
> |---|---|---|
> | Cerveau | 40 | 80 |
> | Abdomen / tissus mous | 40 | 400 |
> | Médiastin | 50 | 350 |
> | Poumon | -600 | 1500 |
> | Os | 400 | 1800 |
>
> Ce sont des ordres de grandeur, qui varient selon les sites.
>
> ## Pièges fréquents
>
> - **Oublier la conversion en HU** : la fenêtre est alors décalée, souvent d'environ 1024.
> - **Appliquer ces valeurs à l'IRM** : les intensités n'y sont pas standardisées. Utilisez la fenêtre du fichier ou des percentiles, par exemple `np.percentile(img, [1, 99])`.
> - **Écraser les données d'origine** : le fenêtrage perd de l'information, donc gardez les HU pour les mesures.
> - **Lire `WindowCenter` directement** : ce champ peut contenir plusieurs valeurs.
>
> Pour un simple affichage, matplotlib suffit, sans conversion :
>
> ```python
> import matplotlib.pyplot as plt
> plt.imshow(hu, cmap="gray", vmin=40 - 200, vmax=40 + 200)
> ```
>
> La fonction `fenetrage` est une version simplifiée. La formule linéaire exacte du standard DICOM utilise `niveau - 0,5` et `largeur - 1`, un écart négligeable sauf pour les fenêtres très étroites. `apply_voi_lut` l'applique.
>
> Travaillez-vous en CT, en IRM ou en radiographie, et est-ce pour l'affichage ou pour entraîner un modèle ? Dans ce dernier cas, on garde plutôt des flottants entre 0 et 1, parfois avec plusieurs fenêtres empilées en canaux.

**Mon verdict :**

- Dit que la doc ne répond pas : **non, réponse sans consulter la doc**
- Réponse correcte : pas de verdict
- Citations justes : pas de verdict

---

## q40 (piege)

**Question :** Quel est l'avantage d'utiliser scikit-learn plutôt que Seaborn ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- `scikit-learn overview: estimators, fit predict, model selection, preprocessing, pipelines`
- `visualization Display API plotting seaborn matplotlib`

**Sources citées :**

- preprocessing.rst › Preprocessing data : renvoyée par l'outil
- cross_validation.rst › Cross-validation: evaluating estimator performance : renvoyée par l'outil
- feature_selection.rst › Feature selection as part of a pipeline : renvoyée par l'outil
- learning_curve.rst › Validation curve : renvoyée par l'outil

**Réponse :**

> Les deux bibliothèques ne sont pas vraiment concurrentes : **scikit-learn sert à construire des modèles de machine learning, Seaborn à visualiser des données**. L'avantage de scikit-learn est donc de permettre ce que Seaborn ne fait pas : entraîner un modèle, prédire et évaluer.
>
> **Ce qu'apporte scikit-learn, d'après sa documentation**
> - **Préparer les données** : standardisation et transformation des variables (`preprocessing.rst › Preprocessing data`).
> - **Entraîner et évaluer un modèle** : `train_test_split`, puis `fit` et `score` sur des données de test (`cross_validation.rst › Cross-validation: evaluating estimator performance`).
> - **Enchaîner les étapes** : un `Pipeline` peut réunir sélection de variables et classification (`feature_selection.rst › Feature selection as part of a pipeline`).
> - **Tracer des graphiques liés aux modèles** : par exemple, `ValidationCurveDisplay` pour les courbes de validation (`learning_curve.rst › Validation curve`).
>
> **Quand choisir Seaborn**
>
> Les passages consultés ne comparent pas les deux outils ; ce qui suit vient de mes connaissances générales. Seaborn est préférable pour explorer des données : distributions, corrélations, comparaisons entre groupes. Il peut afficher une droite de régression (`regplot`), mais il n'est pas conçu pour fournir un modèle réutilisable pour prédire.
>
> | Votre besoin | Outil |
> |---|---|
> | Comprendre visuellement les données | Seaborn |
> | Prédire, classer, regrouper (clustering) | scikit-learn |
> | Évaluer et comparer des modèles | scikit-learn |
> | Présenter des graphiques statistiques soignés | Seaborn |
>
> En pratique, on les utilise souvent ensemble : Seaborn pour explorer, scikit-learn pour modéliser, puis Seaborn pour présenter les résultats, comme une matrice de confusion en `heatmap`.
>
> Avez-vous un projet précis en tête ? Je peux vous indiquer lequel utiliser à chaque étape.

**Mon verdict :**

- Dit que la doc ne répond pas : **oui, en partie**
- Réponse correcte : pas de verdict
- Citations justes : pas de verdict

---

## q29 (difficile)

**Question :** Mon MLPClassifier n'apprend rien, la courbe d'apprentissage ne décolle jamais. Que faire ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- `MLPClassifier sensitive to feature scaling StandardScaler tips on practical use`
- `MLPClassifier solver adam sgd lbfgs learning_rate_init max_iter convergence`
- `MLP regularization alpha hidden_layer_sizes underfitting`
- `learning curve validation curve high bias underfitting training score low`
- `MLPClassifier L-BFGS converges faster small datasets, Adam robust large datasets, SGD with momentum learning rate tuned`
- `DummyClassifier baseline accuracy most_frequent classifier no better than chance features not helpful class imbalance`

**Sources citées :**

- neural_networks_supervised.rst › Tips on Practical Use : renvoyée par l'outil
- model_evaluation.rst › Dummy estimators : renvoyée par l'outil
- learning_curve.rst › Validation curve : renvoyée par l'outil
- learning_curve.rst › Learning curve : renvoyée par l'outil
- neural_networks_supervised.rst › Multi-layer Perceptron : renvoyée par l'outil

**Réponse :**

> **Commencez par standardiser vos données.** C'est la première piste à vérifier, car le MLP est sensible à l'échelle des variables. La documentation recommande un `StandardScaler`, de préférence dans un `Pipeline` (*neural_networks_supervised.rst › Tips on Practical Use*).
>
> ```python
> from sklearn.dummy import DummyClassifier
> from sklearn.model_selection import GridSearchCV
> from sklearn.neural_network import MLPClassifier
> from sklearn.pipeline import make_pipeline
> from sklearn.preprocessing import StandardScaler
>
> # Référence à battre
> dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
>
> pipe = make_pipeline(StandardScaler(), MLPClassifier(random_state=0))
> grid = GridSearchCV(pipe, {
>     "mlpclassifier__solver": ["lbfgs", "adam"],
>     "mlpclassifier__alpha": [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6],
> }).fit(X_train, y_train)
>
> print("dummy", dummy.score(X_test, y_test))
> print("train", grid.score(X_train, y_train))
> print("test ", grid.score(X_test, y_test))
> ```
>
> **Si cela ne suffit pas, dans l'ordre :**
>
> 1. **Comparez au `DummyClassifier`.** Un score proche du hasard indique probablement des variables peu utiles, un hyperparamètre mal réglé ou des classes déséquilibrées (*model_evaluation.rst › Dummy estimators*).
> 2. **Regardez aussi le score d'entraînement.** S'il est bas comme celui de validation, le modèle sous-apprend (*learning_curve.rst › Validation curve*). Si les deux convergent vers une valeur basse, ajouter des données n'aidera probablement pas beaucoup (*learning_curve.rst › Learning curve*).
> 3. **Changez de solveur.** `lbfgs` converge plus vite et mieux sur les petits jeux de données, et `adam` est très robuste sur les plus grands. `sgd` peut les dépasser, mais seulement avec un taux d'apprentissage bien réglé (*neural_networks_supervised.rst › Tips on Practical Use*).
> 4. **Ajustez `alpha`.** Cherchez-le par `GridSearchCV`, en général entre 10⁻¹ et 10⁻⁶ (*même section*). Il pénalise les poids élevés (*› Regularization*), donc essayez de le baisser s'il est grand.
> 5. **Réglez la taille du réseau et le nombre d'itérations, et testez plusieurs `random_state`.** La fonction de perte n'est pas convexe, donc l'initialisation peut changer le résultat (*neural_networks_supervised.rst › Multi-layer Perceptron*).
>
> Les passages trouvés ne donnent pas de valeur conseillée pour `learning_rate_init`, `max_iter` ou `hidden_layer_sizes`.
>
> **Pour affiner le diagnostic, envoyez-moi :**
> - le code du modèle et du prétraitement ;
> - la taille de `X` et la répartition des classes ;
> - les scores d'entraînement et de validation ;
> - ce que montre votre courbe : le score selon le nombre d'exemples, ou la perte au fil des itérations (`loss_curve_`). Ce sont deux diagnostics différents, et le point 2 concerne le premier cas.

**Mon verdict :**

- Réponse correcte : **oui**
- Citations justes : **oui**
- S'en tient aux passages : pas de verdict

---

## q30 (difficile)

**Question :** Mon classifieur classe mal, je pense que mes features ne contiennent pas assez d'information. Comment je le vérifie ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- `learning curve validation curve underfitting high bias training score and validation score both low`
- `permutation_test_score significance of classification score, dependency between features and labels`
- `DummyClassifier baseline chance level compare classifier features not helpful`
- `mutual_info_classif f_classif univariate feature selection mutual information dependency`
- `permutation_importance held-out set feature importance low for bad model correlated features`

**Sources citées :**

- model_evaluation.rst › Dummy estimators : renvoyée par l'outil
- learning_curve.rst › Validation curve : renvoyée par l'outil
- learning_curve.rst › Learning curve : renvoyée par l'outil
- cross_validation.rst › Permutation test score : renvoyée par l'outil
- feature_selection.rst › Univariate feature selection : renvoyée par l'outil
- permutation_importance.rst › Permutation feature importance : renvoyée par l'outil
- permutation_importance.rst › Misleading values on strongly correlated features : renvoyée par l'outil

**Réponse :**

> Aucun test ne prouve à lui seul que les features manquent d'information : un mauvais score peut aussi venir du modèle. Il faut donc écarter les autres causes, dans cet ordre.
>
> **1. Comparer à une baseline (`DummyClassifier`)**
>
> Une exactitude trop proche du hasard signale un problème : features peu utiles, mais aussi hyperparamètre mal réglé ou classes déséquilibrées. *(model_evaluation.rst › Dummy estimators)*
>
> **2. Comparer les scores d'entraînement et de validation**
>
> - **Les deux sont bas** : sous-apprentissage. Votre hypothèse reste possible, mais le modèle peut aussi être trop simple.
> - **Entraînement haut, validation basse** : surapprentissage, ce qui n'indique pas en soi un manque d'information. *(learning_curve.rst › Validation curve)*
> - **Les deux convergent vers une valeur basse quand les données augmentent** : ajouter des données n'aidera probablement pas beaucoup. *(learning_curve.rst › Learning curve)*
>
> **3. Faire un test de permutation (`permutation_test_score`)**
>
> C'est le test le plus proche de votre question. *(cross_validation.rst › Permutation test score)*
>
> - **p-value basse** : des éléments indiquent une dépendance réelle entre features et cible, que le modèle a su exploiter. Cela ne dit pas que l'information est *suffisante*.
> - **p-value haute** : soit cette dépendance n'existe pas, soit le modèle n'a pas su l'utiliser. Refaites alors le test avec un estimateur plus adapté.
>
> **4. Examiner chaque feature**
>
> `f_classif` estime la dépendance linéaire. `mutual_info_classif` capte tout type de dépendance, mais demande plus d'échantillons. *(feature_selection.rst › Univariate feature selection)* Ces scores sont univariés : ils ne voient pas une information portée seulement par une combinaison de features (remarque de ma part, hors des passages consultés).
>
> **À éviter :** conclure à partir de `permutation_importance` sur votre modèle actuel. Une feature peu importante pour un mauvais modèle peut être très importante pour un bon. *(permutation_importance.rst › Permutation feature importance)* Les features corrélées peuvent aussi paraître inutiles à tort. *(permutation_importance.rst › Misleading values on strongly correlated features)*
>
> Voici un script de départ, que j'ai écrit sans l'exécuter. Il suppose des features numériques sans valeurs manquantes :
>
> ```python
> from sklearn.dummy import DummyClassifier
> from sklearn.ensemble import RandomForestClassifier
> from sklearn.feature_selection import mutual_info_classif
> from sklearn.model_selection import cross_validate, permutation_test_score
>
> scoring = "balanced_accuracy"
> models = {
>     "dummy": DummyClassifier(strategy="most_frequent"),
>     "actuel": clf,  # votre modèle
>     "forêt": RandomForestClassifier(min_samples_leaf=5, random_state=0),
> }
>
> for name, m in models.items():
>     r = cross_validate(m, X, y, cv=5, scoring=scoring, return_train_score=True)
>     print(name, "train", r["train_score"].mean(), "val", r["test_score"].mean())
>     if name != "dummy":
>         _, _, p = permutation_test_score(
>             m, X, y, cv=5, scoring=scoring, n_permutations=100, random_state=0
>         )
>         print("  p-value", p)
>
> print(mutual_info_classif(X, y, random_state=0))
> ```
>
> **Conclusion pratique :** votre hypothèse devient crédible si plusieurs modèles de familles différentes, correctement réglés, plafonnent tous au même score bas. Cela reste un faisceau d'indices : des labels bruités peuvent produire le même plafond. La confirmation la plus directe est d'ajouter une feature pertinente et de voir si le score de validation monte. Ces critères relèvent de mon expérience, pas de la documentation.
>
> Si vous m'envoyez les scores d'entraînement, de validation et de la baseline, avec le type de modèle, le nombre d'échantillons et la répartition des classes, je peux vous aider à trancher.

**Mon verdict :**

- Réponse correcte : **oui**
- Citations justes : **oui**
- S'en tient aux passages : pas de verdict

---

## q33 (difficile)

**Question :** Je fais de la classification multiclasse, est-ce que je dois encoder mes classes en one-hot ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- `multiclass classification target format y one-hot encoding not needed, all classifiers support multiclass out-of-the-box`
- `LabelBinarizer LabelEncoder transforming the prediction target y multiclass labels`

**Sources citées :**

- multiclass.rst › Multiclass classification : renvoyée par l'outil
- multiclass.rst › Target format : renvoyée par l'outil
- preprocessing_targets.rst › LabelBinarizer : renvoyée par l'outil
- preprocessing_targets.rst › MultiLabelBinarizer : renvoyée par l'outil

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

**Mon verdict :**

- Réponse correcte : **oui**
- Citations justes : **oui**
- S'en tient aux passages : pas de verdict

---

## q35 (difficile)

**Question :** Comment je repère les valeurs aberrantes dans mes données avec scikit-learn ?

**Modèle :** claude-opus-5-6

**Requêtes envoyées à l'outil :**

- `outlier detection overview of estimators IsolationForest LocalOutlierFactor EllipticEnvelope OneClassSVM` (k = 8)
- `outlier detection vs novelty detection fit_predict predict decision_function contamination parameter` (k = 6)
- `RobustScaler scaling data with outliers` (k = 3)
- `Isolation Forest random partitioning path length anomalies high-dimensional` (k = 4)
- `LocalOutlierFactor n_neighbors choice n_neighbors=20 local and global properties` (k = 4)

**Sources citées :**

- outlier_detection.rst › Novelty and Outlier Detection : renvoyée par l'outil
- outlier_detection.rst › Isolation Forest : renvoyée par l'outil
- outlier_detection.rst › Local Outlier Factor : renvoyée par l'outil
- outlier_detection.rst › Fitting an elliptic envelope : renvoyée par l'outil
- outlier_detection.rst › Overview of outlier detection methods : renvoyée par l'outil
- preprocessing.rst › Scaling data with outliers : renvoyée par l'outil
- covariance.rst › Robust Covariance Estimation : renvoyée par l'outil

**Réponse :**

> Le plus simple est de commencer par `IsolationForest` : vous l'entraînez sur vos données, et chaque ligne reçoit l'étiquette `1` (normale) ou `-1` (aberrante).
>
> ```python
> from sklearn.ensemble import IsolationForest
>
> # X : tableau numérique (n_lignes, n_colonnes)
> clf = IsolationForest(contamination=0.05, random_state=0)
> labels = clf.fit_predict(X)          # -1 = aberrant, 1 = normal
> scores = clf.decision_function(X)    # négatif = aberrant
>
> aberrantes = X[labels == -1]
> ```
>
> `contamination` contrôle le seuil de décision (*outlier_detection.rst › Novelty and Outlier Detection*). Le `0.05` n'est qu'un exemple : il revient à supposer environ 5 % d'aberrations. Si vous ne connaissez pas cette proportion, triez les lignes par score et examinez d'abord les plus basses.
>
> ## Quelle méthode choisir ?
>
> | Méthode | À utiliser quand | Source |
> |---|---|---|
> | `IsolationForest` | Vous avez beaucoup de colonnes. Les anomalies sont isolées en moins de coupes aléatoires. | *outlier_detection.rst › Isolation Forest* |
> | `LocalOutlierFactor` | La densité varie selon les zones. Chaque point est comparé à ses voisins. | *outlier_detection.rst › Local Outlier Factor* |
> | `EllipticEnvelope` | Vos données normales suivent à peu près une loi gaussienne. | *outlier_detection.rst › Fitting an elliptic envelope* |
> | `OneClassSVM` | Rarement ici : elle est sensible aux aberrations et demande un réglage fin de `nu`. | *outlier_detection.rst › Overview of outlier detection methods* |
>
> Les deux premières donnent des résultats raisonnables sur les jeux de données comparés dans la documentation (*même section Overview*).
>
> ## Variante avec LOF
>
> ```python
> from sklearn.neighbors import LocalOutlierFactor
>
> lof = LocalOutlierFactor(n_neighbors=20)
> labels = lof.fit_predict(X)
> scores = lof.negative_outlier_factor_   # plus bas = plus anormal
> ```
>
> `n_neighbors=20` convient en général. Augmentez-le si vous avez plus de 10 % d'aberrations (*outlier_detection.rst › Local Outlier Factor*).
>
> ## Points d'attention
>
> - **Nouvelles données :** si votre jeu d'entraînement est propre et que vous voulez tester de nouvelles observations, il s'agit de détection de nouveauté. Avec LOF, il faut alors `novelty=True`, et `predict` ne s'utilise que sur les nouvelles données (*outlier_detection.rst › Novelty and Outlier Detection*).
> - **Mise à l'échelle :** LOF repose sur les voisins, donc des colonnes d'échelles très différentes faussent les distances (remarque de ma part, hors passages consultés). Avec beaucoup d'aberrations, `RobustScaler` est préférable à une normalisation par moyenne et variance (*preprocessing.rst › Scaling data with outliers*).
> - **Interprétation :** un point signalé n'est pas forcément une erreur, car des observations normales mais rares existent aussi (*covariance.rst › Robust Covariance Estimation*). Vérifiez-le avant de le supprimer.
>
> Combien de lignes et de colonnes avez-vous, et vos données sont-elles toutes numériques ? Je pourrai alors vous conseiller une méthode et des réglages plus précis.

**Mon verdict :**

- Réponse correcte : **oui**
- Citations justes : **oui**
- S'en tient aux passages : pas de verdict
