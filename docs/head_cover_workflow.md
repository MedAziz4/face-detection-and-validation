# Workflow — Classification de coiffe

Les fichiers de coiffe sont regroupés sous `data/head_cover/`, `artifacts/head_cover/` et `reports/head_cover/`. Le code est dans `head_cover/`; les outils de préparation sont dans `tools/`.

## Dossiers

- `data/head_cover/raw/images/` : images autorisées à être utilisées pour le projet.
- `data/head_cover/raw/labels_template.csv` : modèle avec le chemin, la classe et l'identifiant anonyme.
- `data/head_cover/raw/manifest_template.csv` : modèle final attendu par le générateur de crops.
- `data/head_cover/variants/` : crops A et B générés avec le split commun.
- `artifacts/head_cover/models/` : modèles entraînés A et B.
- `reports/head_cover/` : métriques et résultats.

## Lien avec le détecteur

`detector/` contient le détecteur et le module d'identité. `crops.py` à la racine est la définition partagée de la géométrie des crops.

Le détecteur fournit les boîtes de visage. `tools/build_manifest_from_detector.py` combine ces boîtes avec les classes `cap` / `no_cap` et les `subject_id` pour créer le manifeste. Si une image contient plusieurs visages, vérifie l'image et renseigne `face_index` (index à partir de 0) dans `data/head_cover/raw/labels.csv`.

## Étapes

1. Mets les images consenties dans `data/head_cover/raw/images/`, sans noms de personnes dans les fichiers.
2. Copie `data/head_cover/raw/labels_template.csv` en `data/head_cover/raw/labels.csv`, puis indique pour chaque image `path`, `label` et `subject_id`. Garde le même identifiant anonyme pour une même personne, avec et sans coiffe.
3. Lance le service du détecteur sur le port 8001, puis crée le manifeste :

   ```powershell
   python -m uvicorn detector.detector_service:app --port 8001
   ```

   Dans une autre fenêtre PowerShell :

   ```powershell
   python tools/build_manifest_from_detector.py --input data/head_cover/raw/labels.csv --output data/head_cover/raw/manifest.csv
   ```

4. Vérifie les lignes de `manifest.csv`, puis prépare A et B :

   ```powershell
   python tools/prepare_head_crops.py --manifest data/head_cover/raw/manifest.csv --output data/head_cover/variants --crops-module crops
   ```

5. Entraîne et compare les deux variantes :

   ```powershell
   python head_cover/train.py --data data/head_cover/variants --variant A --output artifacts/head_cover/models/head_cover_A.keras
   python head_cover/train.py --data data/head_cover/variants --variant B --output artifacts/head_cover/models/head_cover_B.keras
   python head_cover/evaluate.py --data data/head_cover/variants --model-A artifacts/head_cover/models/head_cover_A.keras --model-B artifacts/head_cover/models/head_cover_B.keras --output reports/head_cover/framing_ab.json
   ```

Le détecteur remplit les coordonnées du visage, mais il ne décide pas si l'image est `cap` ou `no_cap` et ne connaît pas les `subject_id` : ces champs restent à renseigner dans `labels.csv`. Il faut que les deux classes se retrouvent dans train, validation et test après le split par personne. Ne mets pas de base d'identités faciales dans ce dossier.
