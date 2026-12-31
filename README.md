# Inspection visuelle des défauts du bois

Projet IDSI3 de classification multi-étiquette, détection et segmentation.
L’application Streamlit permet de choisir un modèle entraîné, d’analyser une
image et d’exporter les résultats.

## Démarrage

Installer Git LFS et Python 3.12 ou plus récent. Depuis PowerShell, cloner
la branche et récupérer les poids.

~~~powershell
git lfs install
git clone --branch ayoubb https://github.com/ayoub1hub/hybrid-defect-detection.git
cd hybrid-defect-detection
git lfs pull
~~~

Pour un dépôt déjà cloné, exécuter `git lfs install` puis `git lfs pull`
depuis la racine. Git LFS doit être installé pour obtenir les fichiers complets.

Depuis la racine du projet dans PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Les poids de démonstration sont distribués avec Git LFS aux emplacements
suivants.

| Modèle | Emplacement local |
| --- | --- |
| HOG, GLCM, LBP | `results/ml_multilabel_tuned/{hog,glcm,lbp}.joblib` |
| ResNet-50, EfficientNet-B0, Swin-T | `results/dl_multilabel/<modèle>/best.pt` |
| YOLO | `models/weights/yolo/best.pt` |
| U-Net, pilote | `results/unet_runs/pilot_extended/best.pt` |

Les modèles disponibles apparaissent dans l’interface. Choisir une image fournie
ou importer une image, puis lancer l’analyse. Les poids peuvent aussi être
recréés avec les scripts d’entraînement, selon les guides ci-dessous.

## Organisation

| Dossier | Contenu |
| --- | --- |
| `app.py`, `ui/` | Interface Streamlit |
| `models/` | Implémentations ML, DL, détection et segmentation |
| `scripts/` | Préparation, entraînement, évaluation et vidéo |
| `finetuning/` | Ajustement des réseaux et de RetinaNet |
| `benchmarking/` | Compilation des métriques de classification |
| `results/` | Mesures légères conservées dans Git |
| `notebooks/` | Expériences Kaggle |
| `examples/` | Images et vidéo d’exemple |
| `metadata/` | Correspondance des images et masques |
| `docs/` | Guides d’utilisation et d’entraînement |
| `tests/` | Tests automatisés |

## Résultats

Le benchmark compare HOG + SVM, GLCM + SVM, LBP + forêt aléatoire,
ResNet-50, EfficientNet-B0 et Swin-T sur une classification multi-étiquette.
Swin-T obtient le meilleur F1 macro de validation enregistré, 61,96 %.
Le test déjà consulté reste exploratoire. Les métriques de détection et de
segmentation répondent à des tâches différentes.

Les mesures se trouvent dans `results/benchmarks/multilabel_comparison.csv`.
Les graphiques, vidéos annotées et fiches d’erreurs sont des sorties locales.
Le script `scripts/analyze_swin_errors.py` permet de régénérer l’analyse
des erreurs avec les données et le modèle requis.

## Démonstration vidéo

~~~powershell
.\.venv\Scripts\python.exe scripts/live_inspection.py --list-models
.\.venv\Scripts\python.exe scripts/live_inspection.py --source 0
.\.venv\Scripts\python.exe scripts/live_inspection.py --source examples/videos/wood_demo.mp4
~~~

Choisir le numéro de YOLO à l’invite. La vidéo fournie simule un mouvement à
partir de photos. Voir le [guide vidéo](docs/video.md) pour l’export et les
options de traitement.

## Préparer les données et reproduire les expériences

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

Le jeu complet est volumineux et reste hors de Git. Pour le préparer, exécuter les commandes suivantes.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
~~~

Les guides [ML et DL](docs/dl_benchmark.md), [YOLO](finetuning/README.md),
[ResNet-50 COCO](docs/resnet50_coco.md) et [U-Net](docs/unet.md) décrivent
les expériences et leurs dépendances.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-coco.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe benchmarking/compare.py
~~~

## Fichiers locaux

`academic_deliverables/livraison/` contient le rapport, les sources LaTeX et
le PowerPoint pour le jury. Ce dossier est exclu de Git. `local/` contient
les archives de travail et anciens essais. Le jeu complet,
l’environnement virtuel et les sorties générées sont également exclus.
