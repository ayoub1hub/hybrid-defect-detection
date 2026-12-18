# Audit du dataset Kodytek

Ce travail décrit le jeu de données de défauts du bois et mesure le déséquilibre des classes. Le script utilise la version Hugging Face de Kodytek, qui contient les images JPEG et les annotations par boîtes. La publication originale fournit aussi des cartes sémantiques.

- [Dataset Hugging Face](https://huggingface.co/datasets/iluvvatar/wood_surface_defects)
- [Publication et données originales sur Zenodo](https://zenodo.org/records/4694695)
- Référence à citer · P. Kodytek, A. Bodzas et P. Bilik, *A large-scale image dataset of wood surface defects for automated vision-based quality control processes*, F1000Research, 2022. Licence CC BY 4.0.

## Structure

```text
scripts/
  inspect_data.py
.gitignore
README.md
requirements.txt
```

## Données et observations

La version Hugging Face compte 20 276 images de 2 800 × 1 024 pixels. Le relevé des annotations originales donne 43 974 objets et 1 992 images sans objet annoté. Le comptage par image et classe correspond au manifeste Hugging Face après lecture des nombres à virgule décimale dans les annotations originales.

| Classe | Objets |
| --- | ---: |
| Live_Knot | 21 224 |
| Dead_Knot | 11 985 |
| resin | 3 455 |
| knot_with_crack | 2 276 |
| Crack | 2 169 |
| Marrow | 1 181 |
| Quartzity | 1 075 |
| Knot_missing | 503 |
| Blue_Stain | 96 |
| overgrown | 10 |

Les deux classes de nœuds représentent 75,52 % des objets. Le rapport entre la classe la plus fréquente et la moins fréquente est d’environ 2 122 pour 1. Les dix objets `overgrown` proviennent de six images. Le dossier local `Images1` contient 2 000 BMP seulement. Les pixels des autres images originales n’ont pas été comparés à la version JPEG.

## Utilisation

Créer un environnement Python et installer les dépendances.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Télécharger la version Hugging Face et produire le relevé.

```powershell
python scripts/inspect_data.py
```

Le téléchargement est mis en cache dans `data/`. Le script écrit les répartitions des classes et des résolutions ainsi qu’un résumé JSON dans `reports/`. Pour reproduire exactement un relevé, fournir un identifiant de révision Hugging Face avec `--revision`.

Les images et rapports générés restent locaux. L’audit ne modifie aucune annotation et ne lance aucun entraînement.
