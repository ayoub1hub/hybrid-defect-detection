# EDA des défauts du bois

Ce projet explore la distribution des classes du dataset Kodytek sur Hugging Face. Deux analyses utilisent la même méthode de comptage et de sélection des images.

1. **Deux classes majoritaires** · les deux classes ayant le plus de boîtes annotées.
2. **Toutes les classes** · toutes les classes présentes dans le dataset.

Chaque analyse produit un graphique des effectifs et deux images sources par classe lorsque deux images sont disponibles. Les boîtes de la classe sont dessinées sur les images, avec un agrandissement d’un défaut.

## Sources

- [Dataset Hugging Face](https://huggingface.co/datasets/iluvvatar/wood_surface_defects)
- [Données originales sur Zenodo](https://zenodo.org/records/4694695)
- P. Kodytek, A. Bodzas et P. Bilik, *A large-scale image dataset of wood surface defects for automated vision-based quality control processes*, F1000Research, 2022. Licence CC BY 4.0.

Le dataset contient 20 276 images et 43 974 objets annotés. Les deux classes majoritaires sont Live_Knot et Dead_Knot. Elles représentent environ 75,52 % des objets.

## Structure

    scripts/
      inspect_data.py
      eda.py
    reports/
      eda/
        top2/
        all/
    .gitignore
    README.md
    requirements.txt

## Catégories et partitions

Deux expériences sont définies dans `config/categories.json`.

| Expérience | Catégories |
| --- | --- |
| `all` | Live_Knot, Dead_Knot, resin, knot_with_crack, Crack, Marrow, Quartzity, Knot_missing, Blue_Stain, overgrown |
| `top2` | Live_Knot, Dead_Knot |

L’ordre des catégories définit leurs identifiants à partir de 0. La catégorie `overgrown` est conservée dans `all` pour cette expérience. Son faible effectif limite la fiabilité de son évaluation.

Une partition commune est construite par image source avec une stratification multi-étiquette sur toutes les classes. Les proportions visées sont 80 % pour l’entraînement, 10 % pour la validation et 10 % pour le test. Une image garde la même partition dans les deux expériences. Les proportions peuvent varier pour les classes rares.

Après l’installation des dépendances, lancer depuis la racine du projet

    python -m pip install -r requirements.txt
    python scripts/create_splits.py --seed 42

Pour fixer la révision du dataset, ajouter `--revision` suivi du SHA de la révision Hugging Face. Utiliser la même révision et les partitions générées pour toutes les expériences.

## Sorties des partitions

- `splits/all.csv` contient toutes les images et les catégories des dix classes.
- `splits/top2.csv` contient les images portant au moins une annotation Live_Knot ou Dead_Knot et les catégories correspondantes.
- `reports/splits/class_support.csv` indique le nombre d’images par classe, expérience et partition.
- `reports/splits/summary.json` indique la graine, la révision demandée et les effectifs des partitions.

Les listes `class_ids` et `labels` sont encodées en JSON. Chaque ligne contient aussi `image_id`, `dataset_row` et `split`. Pour `top2`, ne sélectionner que les objets des deux classes lors de la création des crops. Une image peut contenir d’autres défauts.

## Installation et génération

Créer un environnement virtuel à la racine du projet, puis installer les dépendances ML classique. Dans PowerShell

```powershell
cd $HOME\Desktop\hybrid-defect-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pour activer cet environnement lors des prochaines sessions, ouvrir PowerShell dans le dossier du projet et exécuter

```powershell
.\.venv\Scripts\Activate.ps1
```

Puis lancer les scripts, par exemple

```powershell
python scripts/eda.py --scope both
```

Pour quitter l’environnement virtuel

```powershell
deactivate
```

Pour générer une seule analyse

    python scripts/eda.py --scope top2
    python scripts/eda.py --scope all

La sélection des images utilise la graine 42 par défaut. Les options --seed et --revision permettent de fixer la graine et la révision Hugging Face.

## Sorties EDA

Chaque dossier, reports/eda/top2 et reports/eda/all, contient

- class_distribution.png · effectifs des classes sur une échelle logarithmique.
- class_distribution.csv · nombres d’objets et d’images par classe, proportions dans le dataset et dans l’analyse.
- examples_NOM_DE_CLASSE.png · deux images sources annotées et leurs agrandissements.
- selected_images.csv · identifiants des images sélectionnées.
- summary.json · périmètre, graine et révision demandée.

Le script scripts/inspect_data.py produit aussi un relevé des résolutions et un résumé général dans reports. Ces fichiers restent locaux.

## Évaluation commune

`scripts/evaluate.py` fournit la fonction `evaluate(y_true, y_pred, labels)` pour les modèles de classification à une étiquette par crop. Les valeurs doivent être les noms des classes de `config/categories.json` dans l’ordre de l’expérience choisie.

```python
from scripts.evaluate import evaluate, save_evaluation

labels = ["Live_Knot", "Dead_Knot"]
metrics = evaluate(y_true, y_pred, labels)
save_evaluation(metrics, "results/top2_evaluation")
```

Le F1 macro est la moyenne des F1 des classes configurées. Une classe sans exemple réel ni prédiction reçoit un F1 de zéro. Le rappel vaut zéro lorsqu’une classe ne possède aucun exemple réel. Les effectifs sont disponibles dans `support_per_class`.

La matrice de confusion utilise les classes réelles en lignes et les prédictions en colonnes, dans l’ordre de `labels`.

Pour évaluer un CSV contenant les colonnes `label` et `prediction`

```powershell
python -m pip install -r requirements.txt
python scripts/evaluate.py --input results/predictions.csv --scope top2 --output results/evaluation_top2
```

Utiliser `--scope all` pour les dix classes. Les sorties sont `metrics.json`, `recall_per_class.csv` et `confusion_matrix.csv`.

## ML classique

`scripts/train_classical.py` classe les crops des défauts annotés. Les descripteurs disponibles sont les pixels bruts en niveaux de gris, HOG, LBP et la combinaison HOG + LBP. Les modèles sont SVM linéaire, régression logistique, Random Forest et CART.

Le script utilise `splits/all.csv` ou `splits/top2.csv` pour conserver les partitions par image source. Les boîtes invalides sont ignorées et comptabilisées dans `run.json`. Les autres crops sont redimensionnés avec conservation des proportions sur un fond gris de 64 × 64 pixels.

Pour comparer les modèles avec HOG et LBP combinés

```powershell
python -m pip install -r requirements.txt
python scripts/train_classical.py --scope top2 --features combined --model all
python scripts/train_classical.py --scope all --features combined --model all
```

Pour comparer les descripteurs avec un seul modèle

```powershell
python scripts/train_classical.py --scope top2 --features hog --model svm
python scripts/train_classical.py --scope top2 --features lbp --model svm
```

Pour comparer les modèles linéaires sur les pixels bruts en niveaux de gris de 64 × 64 pixels

```powershell
python scripts/train_classical.py --scope top2 --features raw --model linear
python scripts/train_classical.py --scope all --features raw --model linear
```

L’option `--model linear` lance le SVM linéaire et la régression logistique. Les options `--model svm`, `--model logreg`, `--model rf` et `--model cart` sélectionnent un seul modèle. `--model all` lance les quatre modèles. L’option `--revision` permet de fixer la révision Hugging Face utilisée pour les partitions.

Les modèles sont enregistrés dans `models/classical/`. Les résultats se trouvent dans `results/classical/NOM_DE_L_EXPERIENCE/validation/` et `test/` avec les métriques, la matrice de confusion et les prédictions. Ces dossiers restent locaux.

Comparer les configurations sur la validation avant de retenir un modèle pour le test. Le script exporte les deux évaluations pour chaque modèle entraîné. Random Forest peut demander beaucoup de mémoire et de temps sur `all`.

### Exécution accélérée

Les descripteurs sont mis en cache dans `data/features/` pour chaque combinaison de périmètre et de descripteur. Les exécutions suivantes réutilisent le cache. Le premier passage extrait toujours les descripteurs de toutes les partitions.

```powershell
python scripts/train_classical.py --scope top2 --features combined --model linear --workers 4
python scripts/train_classical.py --scope top2 --features combined --model rf --workers 4 --trees 100
```

Pour un premier essai rapide avec 2 000 images sources d’entraînement

```powershell
python scripts/train_classical.py --scope top2 --features combined --model all --train-images 2000 --workers 4
```

La sélection des images d’entraînement est aléatoire et reproductible avec `--seed`. Les classes rares peuvent être absentes de cet échantillon. La validation et le test restent complets.

Pour limiter uniquement le nombre de crops utilisés pendant l’entraînement

```powershell
python scripts/train_classical.py --scope top2 --features combined --model all --max-train-per-class 1000
```

Avec `--max-train-per-class`, les descripteurs de toutes les images sont encore extraits au premier passage. Les résultats des essais limités portent un suffixe indiquant la limite et la graine.

Random Forest utilise 100 arbres par défaut, avec une profondeur maximale de 20 et au moins deux exemples par feuille. Ajuster `--trees` et `--max-depth` pour modifier ce compromis. `--workers` contrôle les threads d’extraction et de Random Forest.

Utiliser `--rebuild-cache` après un changement de données ou de dépendances. Pour des résultats reproductibles, préciser aussi `--revision` avec la révision Hugging Face utilisée pour créer les partitions.

Pour les grands descripteurs bruts, `--linear-solver sgd` utilise une optimisation stochastique pour le SVM linéaire et la régression logistique. Les résultats sont enregistrés avec le suffixe `_sgd`. Les réglages de régularisation et le solveur diffèrent du mode standard.

```powershell
python scripts/train_classical.py --scope all --features raw --model linear --linear-solver sgd --workers 4
```

## Résultats du ML classique

Résultats relevés dans les fichiers de métriques existants. L’accuracy est indiquée en pourcentage et le F1 macro sur une échelle de 0 à 1. `top2` couvre Live_Knot et Dead_Knot. `all` couvre les dix classes, y compris `overgrown`. `combined` associe HOG et LBP.

Les essais avec SGD utilisent une optimisation différente de LinearSVC. Les scores SGD sont indiqués explicitement.

### top2

| Descripteur | Modèle | Accuracy validation | F1 macro validation | Accuracy test | F1 macro test |
| --- | --- | ---: | ---: | ---: | ---: |
| raw | SVM | 76.77% | 0.7569 | 77.93% | 0.7666 |
| raw | Régression logistique | 79.32% | 0.7837 | 79.63% | 0.7846 |
| raw | Random Forest | 86.49% | 0.8562 | 87.89% | 0.8696 |
| raw | CART | 80.68% | 0.7903 | 81.24% | 0.7938 |
| hog | SVM | 78.04% | 0.7711 | 76.96% | 0.7569 |
| hog | Régression logistique | 78.59% | 0.7767 | 77.81% | 0.7660 |
| hog | Random Forest | 76.17% | 0.7432 | 76.72% | 0.7440 |
| hog | CART | 66.69% | 0.6436 | 65.82% | 0.6322 |
| lbp | SVM | 71.53% | 0.7066 | 72.56% | 0.7139 |
| lbp | Régression logistique | 71.65% | 0.7074 | 72.74% | 0.7152 |
| lbp | Random Forest | 73.44% | 0.7170 | 76.35% | 0.7437 |
| lbp | CART | 64.02% | 0.6193 | 64.21% | 0.6197 |
| combined | SVM | 79.32% | 0.7847 | 79.51% | 0.7829 |
| combined | Régression logistique | 79.41% | 0.7857 | 80.09% | 0.7889 |
| combined | Random Forest | 76.86% | 0.7511 | 77.41% | 0.7515 |
| combined | CART | 67.20% | 0.6510 | 66.94% | 0.6414 |

Meilleur F1 macro de validation dans les résultats disponibles  ·  Random Forest et `raw` (0.8562).

| Classe | Rappel test | Effectif test |
| --- | ---: | ---: |
| Live_Knot | 88.93% | 2122 |
| Dead_Knot | 86.01% | 1172 |

### all

| Descripteur | Modèle | Accuracy validation | F1 macro validation | Accuracy test | F1 macro test |
| --- | --- | ---: | ---: | ---: | ---: |
| raw | SVM SGD | 63.66% | 0.4276 | 64.64% | 0.4335 |
| raw | Régression logistique SGD | 63.68% | 0.4280 | 64.62% | 0.4368 |
| raw | Random Forest | 72.00% | 0.5625 | 74.21% | 0.5922 |
| raw | CART | 61.98% | 0.4406 | 64.48% | 0.4660 |
| hog | SVM | 66.30% | 0.4084 | 65.77% | 0.3926 |
| hog | Régression logistique | 61.66% | 0.4055 | 61.43% | 0.3906 |
| hog | Random Forest | 64.94% | 0.4519 | 64.94% | 0.4304 |
| hog | CART | 53.25% | 0.3572 | 53.66% | 0.3895 |
| lbp | SVM | 54.03% | 0.3698 | 54.55% | 0.3750 |
| lbp | Régression logistique | 47.46% | 0.3615 | 46.00% | 0.3482 |
| lbp | Random Forest | 59.04% | 0.4428 | 59.72% | 0.4534 |
| lbp | CART | 47.23% | 0.3033 | 46.85% | 0.3089 |
| combined | SVM | 69.22% | 0.4585 | 68.57% | 0.4493 |
| combined | Régression logistique | 66.53% | 0.4812 | 64.64% | 0.4485 |
| combined | Random Forest | 66.32% | 0.5282 | 66.37% | 0.4783 |
| combined | CART | 56.19% | 0.4038 | 55.22% | 0.3737 |

Meilleur F1 macro de validation dans les résultats disponibles  ·  Random Forest et `raw` (0.5625).

| Classe | Rappel test | Effectif test |
| --- | ---: | ---: |
| Live_Knot | 70.55% | 2122 |
| Dead_Knot | 82.08% | 1172 |
| resin | 76.99% | 339 |
| knot_with_crack | 61.67% | 227 |
| Crack | 82.57% | 218 |
| Marrow | 65.79% | 114 |
| Quartzity | 70.00% | 100 |
| Knot_missing | 80.00% | 50 |
| Blue_Stain | 42.86% | 7 |
| overgrown | 0.00% | 1 |

Les classes rares ont peu d’exemples de test, leurs scores de rappel sont donc sensibles à quelques prédictions. Les matrices de confusion et prédictions sont conservées localement dans `results/classical/<expérience>/validation/` et `test/`.
