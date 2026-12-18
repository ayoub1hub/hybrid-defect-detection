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

Les sorties EDA de ces deux dossiers sont prévues pour le dépôt Git. Le cache des données et les autres rapports restent ignorés.

Le script scripts/inspect_data.py produit aussi un relevé des résolutions et un résumé général dans reports. Ces fichiers restent locaux.
