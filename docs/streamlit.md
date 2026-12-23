# Interface Streamlit

Depuis la racine du projet, installez les dépendances puis lancez l’interface.

```powershell
python -m pip install -r requirements-streamlit.txt
python -m streamlit run app.py
```

1. Sélectionnez un modèle dans la liste de la barre latérale.
2. Importez une image JPG, PNG, BMP ou WEBP, ou choisissez **Exemple fourni**. Si le dataset est installé, **Exemple du dataset** est aussi disponible.
3. Cliquez sur **Lancer l’analyse**.
4. Consultez les résultats et exportez le CSV. Les détecteurs permettent aussi de télécharger l’image annotée.

## Emplacement des modèles

L’interface affiche les fichiers présents dans ces emplacements.

| Modèles | Emplacement |
|---|---|
| Swin-T, ResNet-18/34/50/101/152, EfficientNet-B0, ResNet-50 COCO | `results/dl_multilabel/<modèle>/best.pt` |
| HOG, GLCM, LBP | `results/ml_multilabel_tuned/{hog,glcm,lbp}.joblib` |
| YOLO | `models/weights/yolo/best.pt` ou `runs/**/weights/best.pt` |
| RetinaNet ResNet-50 COCO | `results/resnet50_coco_detection/best.pt` |
| U-Net | `results/unet/best.pt`, `results/unet_pilot/best.pt` ou `results/unet_runs/<essai>/best.pt` |

Les entraînements supplémentaires sont aussi détectés dans
`results/dl_runs/<essai>/<modèle>/best.pt` et
`results/ml_runs/<essai>/<descripteur>.joblib`.
Un modèle apparaît lorsque son fichier existe. Les poids de départ non
entraînés sur le bois ne sont pas proposés.

Les SVM affichent une marge de décision. Les autres classifieurs affichent
une probabilité ou un score sigmoïde, avec les seuils sauvegardés à l’entraînement.
Les modèles de détection produisent des boîtes, avec un seuil réglable.

Les fichiers ML ont été enregistrés avec scikit-learn 1.10.0. Cette version
est indiquée dans les dépendances. Chargez uniquement vos propres checkpoints
ou des fichiers de confiance.
