# Travail de la personne 3 — Coiffe

Ce dossier contient les données d'entrée et les livrables de la partie coiffe. Le code d'entraînement reste dans `head_cover/`, et les outils de préparation restent dans `tools/` pour garder les scripts du projet au même endroit.

## Dossiers

- `raw/images/` : images autorisées à être utilisées pour le projet.
- `raw/labels_template.csv` : modèle à remplir avec le chemin, la classe et l'identifiant anonyme de la personne.
- `raw/manifest_template.csv` : modèle final attendu par le générateur de crops.
- `variants/` : crops A et B générés avec le split commun.
- `models/` : modèles entraînés A et B.
- `reports/` : évaluation, split et résultats.

## Lien avec la personne 1

`person1_results/` contient le détecteur et sa version de `crops.py`. Le fichier `crops.py` à la racine du projet est identique et sert de module partagé par les scripts de la personne 3.

Le détecteur de la personne 1 fournit les boîtes de visage. Le petit outil `tools/build_manifest_from_detector.py` combine ces boîtes avec tes classes `cap` / `no_cap` et tes `subject_id` pour créer le manifeste. Si une image contient plusieurs visages, il faut vérifier l'image et renseigner `face_index` (index à partir de 0) dans `raw/labels.csv`.

## Étapes

1. Mets les images consenties dans `raw/images/`, sans noms de personnes dans les fichiers.
2. Copie `raw/labels_template.csv` en `raw/labels.csv`, puis indique pour chaque image `path`, `label` et `subject_id`. Garde le même identifiant anonyme pour une même personne, avec et sans coiffe.
3. Lance le service du détecteur de la personne 1 sur le port 8001, puis crée le manifeste :

   ```powershell
   python tools/build_manifest_from_detector.py --input person3_work/raw/labels.csv --output person3_work/raw/manifest.csv
   ```

4. Vérifie les lignes de `manifest.csv`, puis prépare A et B :

   ```powershell
   python tools/prepare_head_crops.py --manifest person3_work/raw/manifest.csv --output person3_work/variants --crops-module crops
   ```

5. Entraîne et compare les deux variantes :

   ```powershell
   python head_cover/train.py --data person3_work/variants --variant A --output person3_work/models/head_cover_A.keras
   python head_cover/train.py --data person3_work/variants --variant B --output person3_work/models/head_cover_B.keras
   python head_cover/evaluate.py --data person3_work/variants --model-A person3_work/models/head_cover_A.keras --model-B person3_work/models/head_cover_B.keras --output person3_work/reports/framing_ab.json
   ```

Le détecteur remplit les coordonnées du visage, mais il ne décide pas si l'image est `cap` ou `no_cap` et ne connaît pas les `subject_id` : ces champs restent à renseigner dans `labels.csv`. Il faut que les deux classes se retrouvent dans train, validation et test après le split par personne. Ne mets pas de base d'identités faciales dans ce dossier.
