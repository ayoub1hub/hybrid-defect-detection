# Hybrid Defect Detection

Projet de détection visuelle des défauts de surface du bois avec le dataset
[`iluvvatar/wood_surface_defects`](https://huggingface.co/datasets/iluvvatar/wood_surface_defects).
Le dataset fournit des images et des annotations sous forme de boîtes englobantes
(`objects`: `bb` au format normalisé `[x_centre, y_centre, largeur, hauteur]`, et
`label`). Le pipeline convertit ces annotations au format YOLO et entraîne un
modèle Ultralytics.

## Installation

Python 3.10 ou 3.11 recommandé. Depuis la racine du dépôt :

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux : source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Inspecter les données d'abord

Avant de créer les fichiers YOLO, affichez les statistiques et des planches
d'images exemples :

```bash
python scripts/inspect_data.py
```

Le script compare les images annotées, les listes `objects` vides (images
négatives selon les annotations) et les annotations absentes ou nulles. Il
enregistre des aperçus dans `data/inspection/`. Une liste vide signifie
« aucun défaut annoté », pas nécessairement « image dont on a vérifié qu'elle
est sans défaut » : contrôlez les images avant de les utiliser comme négatifs.
Les lignes dont les annotations sont absentes/nulles doivent être vérifiées ou
exclues, jamais assimilées automatiquement à des images sans défaut.

## Préparer les données

```bash
python scripts/prepare_data.py --output data/wood_yolo
```

Le script télécharge le split source depuis Hugging Face, crée des partitions
train/validation/test reproductibles (80/10/10 par défaut), écrit les images et
les fichiers d'annotations YOLO, puis génère `data.yaml`. Les images sans défaut
annoté reçoivent un fichier d'annotation vide et restent dans le jeu de données.

## Entraîner

```bash
python scripts/train.py --data data/wood_yolo/data.yaml --model yolo11n.pt --epochs 50 --imgsz 640
```

Les résultats Ultralytics sont enregistrés dans `runs/detect/wood_defects`.
Pour prédire sur une image :

```bash
yolo predict model=runs/detect/wood_defects/weights/best.pt source=chemin/vers/image.jpg
```

Les données téléchargées et les poids ne sont pas versionnés dans Git. Consultez
la carte Hugging Face pour les conditions d'utilisation et les détails du dataset.

## Classification des défauts du bois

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

## Résultats CNN et MLP — expérience initiale Colab

Le notebook initial a terminé les 42 combinaisons : sept architectures, trois tailles de batch et deux périmètres. Les tableaux ci-dessous montrent l’accuracy et le F1 macro de validation. Les temps sont ceux de cette session Colab et varient selon le GPU attribué.

### `top2`

| Modèle | Batch | Accuracy validation | F1 macro validation | Époques |
| --- | ---: | ---: | ---: | ---: |
| CNN basic | 32 | 88,34 % | 0.8758 | 12 |
| CNN basic | 64 | 87,89 % | 0.8676 | 6 |
| CNN basic | 128 | 88,55 % | 0.8765 | 11 |
| CNN VGG | 32 | 88,13 % | 0.8740 | 11 |
| CNN VGG | 64 | 87,55 % | 0.8683 | 5 |
| CNN VGG | 128 | 88,46 % | 0.8742 | 8 |
| CNN résiduel | 32 | 88,25 % | 0.8720 | 6 |
| CNN résiduel | 64 | 88,31 % | 0.8745 | 4 |
| CNN résiduel | 128 | 88,52 % | 0.8777 | 10 |
| CNN séparable | 32 | 88,37 % | 0.8757 | 6 |
| CNN séparable | 64 | 88,83 % | 0.8797 | 11 |
| CNN séparable | 128 | 88,49 % | 0.8755 | 11 |
| MLP basic | 32 | 81,13 % | 0.7912 | 7 |
| MLP basic | 64 | 80,80 % | 0.7784 | 6 |
| MLP basic | 128 | 79,16 % | 0.7498 | 3 |
| MLP large | 32 | 63,20 % | 0.3873 | 4 |
| MLP large | 64 | 77,83 % | 0.7696 | 3 |
| MLP large | 128 | 80,31 % | 0.7791 | 3 |
| MLP régularisé | 32 | 47,58 % | 0.4447 | 4 |
| MLP régularisé | 64 | 60,96 % | 0.6060 | 5 |
| MLP régularisé | 128 | 85,04 % | 0.8442 | 12 |

### `all` — 10 classes

| Modèle | Batch | Accuracy validation | F1 macro validation | Époques |
| --- | ---: | ---: | ---: | ---: |
| CNN basic | 32 | 82,06 % | 0.6577 | 12 |
| CNN basic | 64 | 81,69 % | 0.6295 | 10 |
| CNN basic | 128 | 79,60 % | 0.5101 | 8 |
| CNN VGG | 32 | 83,76 % | 0.7264 | 12 |
| CNN VGG | 64 | 84,52 % | 0.7265 | 12 |
| CNN VGG | 128 | 84,19 % | 0.7388 | 12 |
| CNN résiduel | 32 | 77,10 % | 0.4694 | 3 |
| CNN résiduel | 64 | 83,18 % | 0.7146 | 12 |
| CNN résiduel | 128 | 54,01 % | 0.3023 | 4 |
| CNN séparable | 32 | 83,23 % | 0.6832 | 12 |
| CNN séparable | 64 | 82,77 % | 0.6883 | 6 |
| CNN séparable | 128 | 81,37 % | 0.6766 | 9 |
| MLP basic | 32 | 56,83 % | 0.1190 | 6 |
| MLP basic | 64 | 66,55 % | 0.1981 | 5 |
| MLP basic | 128 | 66,16 % | 0.2333 | 5 |
| MLP large | 32 | 47,94 % | 0.0648 | 5 |
| MLP large | 64 | 54,10 % | 0.1041 | 5 |
| MLP large | 128 | 65,59 % | 0.2075 | 5 |
| MLP régularisé | 32 | 75,05 % | 0.5346 | 11 |
| MLP régularisé | 64 | 38,41 % | 0.2187 | 8 |
| MLP régularisé | 128 | 35,68 % | 0.2732 | 8 |

### Évaluation finale sur test

| Périmètre | Modèle choisi sur validation | Batch | Accuracy test | F1 macro test |
| --- | --- | ---: | ---: | ---: |
| `top2` | CNN séparable | 64 | 90,50 % | 0,8965 |
| `all` — 10 classes | CNN VGG | 128 | 85,22 % | 0,7396 |

Rappels par classe pour le meilleur modèle `top2`

| Classe | Rappel test | Effectif test |
| --- | ---: | ---: |
| Live_Knot | 92,51 % | 2 122 |
| Dead_Knot | 86,86 % | 1 172 |

Rappels par classe pour le meilleur modèle `all` à dix classes

| Classe | Rappel test | Effectif test |
| --- | ---: | ---: |
| Live_Knot | 85,39 % | 2 122 |
| Dead_Knot | 84,81 % | 1 172 |
| resin | 85,84 % | 339 |
| knot_with_crack | 72,69 % | 227 |
| Crack | 94,95 % | 218 |
| Marrow | 93,86 % | 114 |
| Quartzity | 79,00 % | 100 |
| Knot_missing | 92,00 % | 50 |
| Blue_Stain | 85,71 % | 7 |
| overgrown | 0,00 % | 1 |

### Lecture des résultats

- `top2` est stable entre les batch sizes pour les CNN. Le meilleur F1 macro de validation est 0,8797 avec le CNN séparable et batch 64.
- Sur `all`, CNN VGG batch 128 obtient le meilleur F1 macro de validation (0,7388). L’accuracy est plus élevée que le F1 macro, car les classes sont déséquilibrées.
- Les MLP sont derrière les CNN sur `all`. Le meilleur MLP atteint 0,5346 de F1 macro en validation. Pour `top2`, le meilleur MLP régularisé atteint 0,8442.
- Le test `all` contient un seul crop `overgrown` et sept crops `Blue_Stain`. Le rappel d’`overgrown` vaut 0 % sur un seul exemple et ne constitue pas une estimation stable.
- Le fine-tuning conserve les deux périmètres du benchmark : `top2` et `all` à dix classes, y compris `overgrown`. Il compare les CNN séparable et VGG, deux taux d’apprentissage, une augmentation légère et deux méthodes de pondération. Le test n’intervient pas dans le choix des paramètres. Le rappel d’`overgrown` reste très incertain, car le test ne contient qu’un exemple de cette classe.

Les résultats du fine-tuning Kaggle sont présentés ci-dessous.

## Fine-tuning CNN sur Kaggle

Le [notebook Kaggle](notebooks/wood_defect_finetuning_kaggle.ipynb) télécharge les données depuis Hugging Face. Il a préparé les 43 974 crops valides, dont 850 signalés pour leur petite taille. Les crops signalés sont conservés. La partition 80/10/10 est faite par image source. `top2` contient deux classes et `all` les dix classes.

### Scores de test

| Périmètre | Configuration sélectionnée sur validation | Accuracy test | F1 macro test |
| --- | --- | ---: | ---: |
| `top2` | CNN séparable, batch 64, LR 0,001, sans augmentation, `sqrt_cap5` | 90,07 % | 0,8914 |
| `all` | CNN VGG, batch 128, LR 0,0003, avec augmentation, `sqrt_cap5` | 84,62 % | 0,7342 |

Le benchmark initial indiquait respectivement 0,8965 et 0,7396 de F1 macro test. Les nouveaux scores sont légèrement inférieurs. Les effectifs de test par classe concordent avec ceux du benchmark initial pour `all`. Une comparaison stricte demande de vérifier aussi les identifiants des images et le prétraitement des deux expériences.

### Essais de validation

| Périmètre | Modèle | LR | Augmentation | Pondération | Accuracy | F1 macro |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `top2` | `cnn_separable` | 0.001 | non | `sqrt_cap5` | 0.8895 | 0.8807 |
| `top2` | `cnn_separable` | 0.001 | non | `balanced_cap10` | 0.8876 | 0.8795 |
| `top2` | `cnn_separable` | 0.001 | oui | `sqrt_cap5` | 0.8864 | 0.8782 |
| `top2` | `cnn_separable` | 0.001 | oui | `balanced_cap10` | 0.8837 | 0.8750 |
| `top2` | `cnn_separable` | 0.0003 | non | `sqrt_cap5` | 0.8810 | 0.8739 |
| `top2` | `cnn_separable` | 0.0003 | non | `balanced_cap10` | 0.8879 | 0.8795 |
| `top2` | `cnn_separable` | 0.0003 | oui | `sqrt_cap5` | 0.8822 | 0.8733 |
| `top2` | `cnn_separable` | 0.0003 | oui | `balanced_cap10` | 0.8861 | 0.8779 |
| `all` | `cnn_vgg` | 0.001 | non | `sqrt_cap5` | 0.8224 | 0.7201 |
| `all` | `cnn_vgg` | 0.001 | non | `balanced_cap10` | 0.8091 | 0.6686 |
| `all` | `cnn_vgg` | 0.001 | oui | `sqrt_cap5` | 0.8231 | 0.7255 |
| `all` | `cnn_vgg` | 0.001 | oui | `balanced_cap10` | 0.7666 | 0.6525 |
| `all` | `cnn_vgg` | 0.0003 | non | `sqrt_cap5` | 0.8328 | 0.7252 |
| `all` | `cnn_vgg` | 0.0003 | non | `balanced_cap10` | 0.8268 | 0.7263 |
| `all` | `cnn_vgg` | 0.0003 | oui | `sqrt_cap5` | 0.8328 | 0.7360 |
| `all` | `cnn_vgg` | 0.0003 | oui | `balanced_cap10` | 0.7802 | 0.6960 |
| `all` | `cnn_separable` | 0.001 | non | `sqrt_cap5` | 0.8263 | 0.7042 |
| `all` | `cnn_separable` | 0.001 | non | `balanced_cap10` | 0.6984 | 0.6318 |
| `all` | `cnn_separable` | 0.001 | oui | `sqrt_cap5` | 0.7930 | 0.6914 |
| `all` | `cnn_separable` | 0.001 | oui | `balanced_cap10` | 0.7779 | 0.6525 |
| `all` | `cnn_separable` | 0.0003 | non | `sqrt_cap5` | 0.8153 | 0.6766 |
| `all` | `cnn_separable` | 0.0003 | non | `balanced_cap10` | 0.7632 | 0.6467 |
| `all` | `cnn_separable` | 0.0003 | oui | `sqrt_cap5` | 0.8061 | 0.6785 |
| `all` | `cnn_separable` | 0.0003 | oui | `balanced_cap10` | 0.7827 | 0.6603 |

### Rappel sur le test `all`

| Classe | Rappel | Effectif |
| --- | ---: | ---: |
| Live_Knot | 86,62 % | 2 122 |
| Dead_Knot | 78,92 % | 1 172 |
| resin | 87,61 % | 339 |
| knot_with_crack | 79,30 % | 227 |
| Crack | 94,50 % | 218 |
| Marrow | 88,60 % | 114 |
| Quartzity | 83,00 % | 100 |
| Knot_missing | 88,00 % | 50 |
| Blue_Stain | 100,00 % | 7 |
| overgrown | 0,00 % | 1 |

Les rappels des deux dernières classes restent très incertains. Le notebook exporte les métriques, les matrices de confusion et les meilleurs modèles dans une archive Kaggle.

## Transfert d’apprentissage avec ResNet-50

Le [notebook Kaggle](notebooks/wood_defect_resnet50_kaggle.ipynb) charge le dataset Hugging Face, crée des crops de 224 × 224 et conserve les partitions par image source. Il entraîne deux modèles, `top2` et `all` à dix classes.

ResNet-50 utilise les poids ImageNet. La première phase entraîne la tête de classification avec la base gelée. La seconde ajuste les couches convolutives du dernier bloc, en gardant les couches de normalisation gelées. Le meilleur checkpoint est choisi sur le F1 macro de validation.

Activer Internet et un GPU dans Kaggle, puis lancer les cellules dans l’ordre. Les résultats de test comprennent l’accuracy, le F1 macro, les rappels et la matrice de confusion. Les modèles et rapports sont exportés dans une archive. Les résultats ResNet-50 restent à mesurer.

La fonction `build_resnet50` et le réglage `unfreeze_last_block` sont aussi disponibles dans `scripts/resnet50.py` pour réutiliser l’architecture avec Keras.
