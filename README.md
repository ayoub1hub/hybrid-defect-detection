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
