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

Dans PowerShell, depuis la racine du projet

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python scripts/eda.py --scope both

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
save_evaluation(metrics, "results/cnn_top2")
```

Le F1 macro est la moyenne des F1 des classes configurées. Une classe sans exemple réel ni prédiction reçoit un F1 de zéro. Le rappel vaut zéro lorsqu’une classe ne possède aucun exemple réel. Les effectifs sont disponibles dans `support_per_class`.

La matrice de confusion utilise les classes réelles en lignes et les prédictions en colonnes, dans l’ordre de `labels`.

Pour évaluer un CSV contenant les colonnes `label` et `prediction`

```powershell
python -m pip install -r requirements.txt
python scripts/evaluate.py --input results/predictions.csv --scope top2 --output results/evaluation_top2
```

Utiliser `--scope all` pour les dix classes. Les sorties sont `metrics.json`, `recall_per_class.csv` et `confusion_matrix.csv`.
