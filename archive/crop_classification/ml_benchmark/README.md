# Benchmark ML sur recadrages

Les trois modèles utilisent les mêmes recadrages en niveaux de gris. Les boîtes
YOLO fournissent la localisation des défauts. Les images sans annotation servent
à produire des recadrages de fond. Une marge de 15 % est appliquée aux boîtes.

Les partitions train, val et test proviennent du dataset YOLO existant. Le
tirage reproductible plafonne chaque classe à 200 exemples en train et 50 dans
chaque partition d’évaluation. Les métriques macro portent sur les classes
présentes dans les vérités terrain de la partition. Les classes rares peuvent
être absentes de certaines partitions.

Les résultats mesurent la classification de recadrages annotés. YOLO mesure
également la localisation sur des images complètes. Les scores de classification
et les mAP de détection ne sont donc pas directement comparables.

Installation et exécution depuis la racine

```powershell
python -m pip install -r requirements-ml.txt
python scripts/benchmark_ml.py
```

Les fichiers joblib contiennent le classifieur, le nom du descripteur et les
classes. Les matrices de confusion et rapports sont enregistrés par modèle et
partition. Le SVM HOG utilise la descente de gradient et peut atteindre sa
limite d’itérations. Les caractéristiques sont mises en cache dans `cache/`.
