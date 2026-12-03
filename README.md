# Contrôle d’accès hospitalier — guide du dépôt

Les dossiers suivent le rôle des fichiers, pas la répartition des personnes. Le guide coiffe détaillé est dans `docs/head_cover_workflow.md`.

```text
detector/  head_cover/  mask/  gateway/   # code des composants
data/                                  # données et crops par composant
artifacts/                             # checkpoints et modèles entraînés
reports/                               # métriques, figures et logs
tools/  tests/  mocks/  samples/  docs/ # support du projet
```

Le guide explique l’installation, les API, les données et le flux d’entraînement.

## 1. Tes responsabilités

Tu es responsable de la partie **coiffe** et de la démonstration :

1. Le service `head_cover` qui classe une image recadrée en `cap` ou `no_cap`.
2. L’expérience A/B : **A = crop visage serré**, **B = crop tête étendu**. Les deux variantes doivent utiliser les mêmes images et le même split par personne.
3. L’évaluation : accuracy, précision/rappel/F1 par classe et matrices de confusion. Le rappel de la classe `cap` est particulièrement utile pour la comparaison.
4. La démo de bout en bout, les cinq cas de test, les diapositives sur la coiffe et l’expérience A/B, et une vidéo de secours si le temps le permet.

Le détecteur et le module partagé `crops.py` fournissent les boîtes et crops nécessaires. Le gateway orchestre les services; conserve leurs contrats cohérents lorsque tu branches les vrais modèles.

## 2. Ce qui est déjà dans ce dépôt

- `detector/` : `model.py`, `geometry.py`, `losses.py`, `inference.py` et `metrics.py` for detection; `dataset.py`, `evaluation.py` et `trainer.py` for training; `embeddings.py` and `identity.py` for identity. `detector_lib.py` preserves the existing detector API.
- `head_cover/app.py` : API FastAPI de classification, mock par défaut ; mode modèle optionnel.
- `head_cover/train.py` et `head_cover/evaluate.py` : entraînement MobileNetV2 et comparaison A/B.
- `mask/` : service de classification du masque, entraînement MobileNetV2 et évaluation.
- `gateway/app.py` : gateway réelle qui orchestre détection, crops, identité et classifications.
- `data/` : manifests, jeux de données et crops générés, classés par composant.
- `artifacts/` : checkpoints et modèles entraînés.
- `reports/` : métriques, courbes, sorties d'évaluation et logs.
- `tools/prepare_mask_crops.py` : prépare des face crops avec split par personne pour le masque.
- `tools/prepare_head_crops.py` : fabrique les deux variantes à partir d’un manifeste et du `crops.py` partagé.
- `mocks/services.py`, `demo.py` et `samples/test_images/` : services simulés et cinq fixtures synthétiques pour tester le flux.
- `tools/health_check.ps1` : vérifie les quatre services mock.

La gateway réelle se lance avec `python -m uvicorn gateway.app:app --port 8004`. Elle utilise par défaut le détecteur `8001`, le masque `8002` et la coiffe `8003`; les URLs peuvent être configurées avec `DETECTOR_URL`, `MASK_URL` et `HEAD_COVER_URL`. Les API des classifieurs doivent être en mode modèle pour produire de vraies prédictions; leurs valeurs par défaut mock servent seulement aux essais de contrat.

Pour chaque visage, la gateway envoie `face_crop` au module d'identité et au classifieur de masque, puis `head_crop` au classifieur de coiffe. Les deux classifieurs sont appelés en parallèle et retentés une fois après une erreur ou un score inférieur au seuil configurable `GATEWAY_CONFIDENCE_THRESHOLD` (0,6 par défaut). Une réponse de classification toujours incertaine ou indisponible donne `manual_check`; une identité inconnue donne `alert` tout en conservant les résultats PPE. Si le détecteur échoue, `/verify` renvoie une erreur HTTP 502 au lieu de déclarer `no_face`.
- `data/head_cover/raw/manifest_template.csv` : modèle de manifeste.

Les fixtures de `samples/test_images/` sont des images graphiques synthétiques. Elles servent à tester les réponses des mocks, **pas** à entraîner ou mesurer un modèle de vision.

## 3. Préparer le dataset de coiffe

Le jeu Roboflow n'est pas inclus dans le dépôt. Si tu le télécharges, conserve-le sous `data/head_cover/raw/source/` et garde son attribution/licence dans les livrables.

**Attention : ce dataset n’est pas directement prêt pour les scripts A/B de ce dépôt.** `train.py` attend des images déjà recadrées dans des dossiers `cap` et `no_cap`. `prepare_head_crops.py` attend un manifeste `path,label,subject_id,x,y,w,h` avec des boîtes de visage et le module `crops.py`. Le dataset exporté fournit des boîtes d’objets YOLO, pas le manifeste visage requis. Les labels « personne avec coiffe » et « absence de coiffe » doivent être inspectés et convertis correctement ; ne renomme pas simplement toutes les classes sans vérifier leurs annotations.

Avant l’entraînement A/B, il faut donc :

1. Inspecter `data.yaml` et quelques annotations YOLO sur les images.
2. Vérifier que `crops.py` et les boîtes visage conviennent au dataset.
3. Construire un manifeste avec les classes `cap` / `no_cap`, un `subject_id` cohérent et une boîte visage pour chaque image.
4. Vérifier que chaque partition train/validation/test contient les deux classes et plusieurs personnes.
5. Générer les crops A/B, puis regarder quelques crops pour vérifier que la coiffe n’est pas coupée.

Sans `crops.py` et boîtes visage, tu peux tester Swagger et les mocks, mais tu ne peux pas encore produire une comparaison A/B conforme à l’énoncé.

## 4. Installation sous Windows (PowerShell)

Ouvre PowerShell dans le dossier du projet :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloque l’activation, tu peux lancer les commandes d’installation avec le Python du venv sans l’activer :

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
```

Les mocks et Swagger n’ont pas besoin de TensorFlow. Pour installer seulement le nécessaire aux tests mock (par exemple si TensorFlow pose un problème de DLL sous Windows) :

```powershell
pip install fastapi python-multipart "uvicorn[standard]" requests Pillow numpy
```

L’entraînement du vrai modèle requiert TensorFlow. Si son import échoue sous Windows, utilise Google Colab ou un environnement TensorFlow compatible ; le problème TensorFlow ne bloque pas les tests mock.

## 5. Tester le flux mock complet

La commande la plus simple démarre les quatre services mock, vérifie leur disponibilité, lance la démo sur cinq images, puis arrête les services :

```powershell
python tools/run_mock_demo.py
```

Résultats attendus : les cinq scénarios sont affichés (conforme, sans masque, sans coiffe, identité inconnue, aucun visage). Ils confirment uniquement le fonctionnement du **flux simulé**.

Autre option : démarrer les quatre services dans quatre fenêtres PowerShell différentes, depuis le dossier projet :

```powershell
python -m uvicorn mocks.services:detect_app --port 8001
python -m uvicorn mocks.services:mask_app --port 8002
python -m uvicorn mocks.services:head_app --port 8003
python -m uvicorn mocks.services:gateway_app --port 8004
```

Dans une cinquième fenêtre, vérifier les services et lancer la démo :

```powershell
powershell -ExecutionPolicy Bypass -File tools/health_check.ps1
python demo.py
```

Pour arrêter les services lancés manuellement, fais `Ctrl+C` dans chaque fenêtre.

## 6. Tester la coiffe avec Swagger

Pour isoler le service de coiffe, démarre-le en mode mock :

```powershell
$env:HEAD_COVER_MODE = "mock"
python -m uvicorn head_cover.app:app --reload --port 8003
```

Ouvre [http://127.0.0.1:8003/docs](http://127.0.0.1:8003/docs).

1. Ouvre `GET /health`, clique **Try it out**, puis **Execute**. Le résultat doit indiquer `mode: mock`.
2. Ouvre `POST /predict`, clique **Try it out**, choisis une image dans `file`, puis **Execute**. La réponse mock attendue est `label: cap`, `confidence: 0.5`.
3. Une erreur `invalid_image` indique que le fichier choisi n’est pas une image lisible.

Cette vérification confirme le contrat HTTP et l’import du service. **Elle ne vérifie pas le dataset ni la qualité de classification**, car le mode par défaut simule la prédiction.

## 7. Entraîner et comparer les vraies variantes A/B

À faire seulement après avoir obtenu `crops.py`, les boîtes visage et un manifeste valide. Le CSV doit avoir ces colonnes :

```text
path,label,subject_id,x,y,w,h
```

Valeurs autorisées pour `label` : `cap` et `no_cap`. Les coordonnées sont `x,y,w,h` en pixels, avec origine en haut à gauche. Les chemins relatifs du manifeste sont résolus depuis le dossier du manifeste.

Générer les crops (split groupé par personne, partagé entre A et B) :

```powershell
python tools/prepare_head_crops.py --manifest data/head_cover/raw/manifest.csv --output data/head_cover/variants --crops-module crops
```

Entraîner les deux variantes :

```powershell
python head_cover/train.py --data data/head_cover/variants --variant A --output artifacts/head_cover/models/head_cover_A.keras
python head_cover/train.py --data data/head_cover/variants --variant B --output artifacts/head_cover/models/head_cover_B.keras
```

Comparer les modèles sur le test set :

```powershell
python head_cover/evaluate.py --data data/head_cover/variants --model-A artifacts/head_cover/models/head_cover_A.keras --model-B artifacts/head_cover/models/head_cover_B.keras --output reports/head_cover/framing_ab.json
```

Le rapport JSON contient les métriques et matrices de confusion. Ne présente aucun score avant la fin de l’entraînement et l’évaluation. Le dataset Roboflow tel quel ne suffit pas à lancer ces commandes : il faut d’abord le préparer comme décrit à la section 3.

## 8. Préparer le classifieur de masque

Le service de masque suit le même principe que le service coiffe : il reçoit un **face crop déjà préparé**, et ne recadre jamais l’image. Le manifeste attendu est `path,label,subject_id,x,y,w,h`, avec les labels `mask` et `no_mask`. Utilise un `subject_id` anonyme stable pour garder toutes les images d'une personne dans la même partition.

Copie `data/mask/raw/labels_template.csv` vers `labels.csv`, puis renseigne le chemin de l'image, son label et un identifiant anonyme stable. Avec le détecteur disponible sur le port 8001, crée le manifeste final et prépare les crops :

```powershell
python tools/build_manifest_from_detector.py --input data/mask/raw/labels.csv --output data/mask/raw/manifest.csv --labels mask no_mask
python tools/prepare_mask_crops.py --manifest data/mask/raw/manifest.csv --output data/mask/crops
```

Le préparateur exige au moins 20 images par classe et vérifie que chaque partition par personne contient les deux labels. C'est uniquement un seuil de démarrage exploratoire, pas assez pour valider un contrôle d'accès réel.

Entraîne puis évalue le modèle :

```powershell
python mask/train.py --data data/mask/crops --output artifacts/mask/models/mask.keras
python mask/evaluate.py --data data/mask/crops --model artifacts/mask/models/mask.keras --output reports/mask/mask_metrics.json
```

Le mapping est explicite (`mask=0`, `no_mask=1`); un score sigmoid supérieur à 0,5 signifie `no_mask`. Priorise le rappel de `no_mask`, inspecte les faux négatifs et évalue aussi sur les crops du détecteur. `MASK_MODE` vaut `mock` par défaut. Pour servir le modèle après l'avoir entraîné, configure `MASK_MODE=model` et `MASK_MODEL` avant de démarrer `uvicorn mask.app:app`. Le mode mock vérifie le contrat uniquement et ne mesure aucune performance visuelle.

Tout résultat est expérimental : le modèle ne doit pas décider seul d'un refus d'accès. Les cas incertains doivent être escaladés vers une vérification humaine.

## 9. Lancer le service coiffe avec un modèle entraîné

Après avoir entraîné B, lancer l’API en mode modèle :

```powershell
$env:HEAD_COVER_MODE = "model"
$env:HEAD_COVER_MODEL = "artifacts/head_cover/models/head_cover_B.keras"
python -m uvicorn head_cover.app:app --reload --port 8003
```

Puis ouvre [http://127.0.0.1:8003/docs](http://127.0.0.1:8003/docs) et envoie un **crop déjà préparé en RGB** à `POST /predict`. Le service ne recadre pas l’image reçue.

## 10. Liste de contrôle pour ta livraison

- [ ] Contrat `/health` et `/predict` vérifié dans Swagger.
- [ ] Mode mock clairement identifié comme simulation.
- [ ] Dataset inspecté et conversion des annotations documentée.
- [ ] `crops.py` et les crops A/B inspectés visuellement.
- [ ] Split sans fuite par personne, commun à A et B.
- [ ] Deux modèles entraînés et métriques testées enregistrées, ou blocages et limites expliqués honnêtement.
- [ ] Service configuré avec la variante retenue, sans remplacer des résultats manquants par des résultats mock.
- [ ] Démo, diapositives coiffe/A-B et vidéo de secours préparées si le temps le permet.

## 11. Fichiers utiles

- Protocole de collecte : `docs/collecte_donnees.md`
- Guide coiffe : `docs/head_cover_workflow.md`
- Questions de soutenance : `docs/questions_soutenance.md`
- Manifeste vide : `data/head_cover/raw/manifest_template.csv`
- Entraînement détecteur : `detector/train.py`
- Service détecteur : `detector/detector_service.py`
- Service : `head_cover/app.py`
- Entraînement : `head_cover/train.py`
- Évaluation : `head_cover/evaluate.py`
- Identités locales : `data/identity/` (ne pas versionner les embeddings)
