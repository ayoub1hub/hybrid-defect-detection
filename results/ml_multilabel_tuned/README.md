# Classification multi-étiquette des images

Chaque image entière est représentée par dix valeurs binaires. Une valeur vaut
1 si au moins une boîte de la classe correspondante est annotée dans l’image.
Une image sans annotation possède un vecteur nul.

HOG et GLCM utilisent un SVM par classe. LBP utilise une forêt aléatoire par
classe. Les descripteurs sont calculés sur une image réduite à 64 × 64 pixels,
ce qui peut effacer les petits défauts. Chaque seuil est choisi sur la validation
en maximisant le F1 de la classe si elle compte au moins cinq positifs et cinq
négatifs. Sinon, le seuil par défaut est conservé.

Le premier essai utilise 1 200 images d’entraînement et 300 images dans chacune
des partitions de validation et de test, tirées avec une graine fixe. Les
résultats sont exploratoires. Le test a aussi été consulté lors du premier
essai. Une nouvelle partition indépendante serait nécessaire pour une évaluation
finale après ajustements.

```powershell
python -m pip install -r requirements-ml.txt
python scripts/benchmark_multilabel.py
python scripts/predict_multilabel.py chemin/vers/image.jpg
```

Pour utiliser toutes les images, ajouter `--train 0 --eval 0`. Les modèles
et leurs seuils sont enregistrés dans les fichiers joblib. Le F1 macro inclut
les dix classes, y compris celles absentes de la partition.
