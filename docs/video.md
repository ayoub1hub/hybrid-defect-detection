# Inspection vidéo en direct

Le programme ouvre une fenêtre OpenCV sur l’ordinateur qui exécute Python.
Il utilise les mêmes modèles que l’interface Streamlit.

## Webcam

Depuis la racine du projet dans PowerShell

```powershell
.\.venv\Scripts\python.exe scripts/live_inspection.py
```

Choisissez le numéro du modèle lorsque le programme le demande. La caméra 0
est utilisée par défaut. Pour une autre caméra, ajoutez `--source 1`.
Appuyez sur **Q** ou **Échap** pour fermer la fenêtre.

## Fichier vidéo

```powershell
.\.venv\Scripts\python.exe scripts/live_inspection.py --source examples/videos/wood_demo.mp4
```

Pour afficher les modèles disponibles ou en sélectionner un directement

```powershell
.\.venv\Scripts\python.exe scripts/live_inspection.py --list-models
.\.venv\Scripts\python.exe scripts/live_inspection.py --source chemin/video.mp4 --model 7
```

Le numéro dépend des modèles présents. YOLO affiche les boîtes et leurs scores,
U-Net affiche un masque et les classifieurs indiquent les classes de l’image entière.

Sur un processeur lent, `--stride 3` analyse une image sur trois. Les résultats
intermédiaires peuvent alors être décalés par rapport au mouvement. `--max-width 960`
limite la largeur de traitement. Les FPS affichés dépendent du matériel.

## Enregistrer une sortie

```powershell
.\.venv\Scripts\python.exe scripts/live_inspection.py --source examples/videos/wood_demo.mp4 --model 7 --output results/videos/ma_video.mp4 --no-window
```

Choisissez un nouveau nom de fichier. La sortie MP4 utilise le codec OpenCV
`mp4v`, lisible notamment avec VLC. La vidéo de démonstration est un mouvement
simulé à partir des photos de `examples/wood`. Elle sert à vérifier le flux.
Un essai avec une vraie caméra reste nécessaire pour mesurer les performances en direct.
