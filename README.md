# Guide de travail — Personne 3

Les livrables sont organisés dans `person1_results/` pour la personne 1 et `person3_work/` pour la partie coiffe de la personne 3. Voir `person3_work/README.md` pour le flux qui relie le détecteur de visages de la personne 1 à la préparation et l'évaluation A/B.

Une interface de démonstration Next.js est disponible dans `frontend/`. Son lancement et le raccordement aux services FastAPI sont décrits dans `frontend/README.md`.

Voir `docs/organisation_projet.md` pour le plan des dossiers. Le code coiffe reste dans `head_cover/`; ses données et livrables sont dans `person3_work/`.

Ce guide explique tes tâches dans le projet d’accès hospitalier, comment installer les dépendances, vérifier l’API avec Swagger et préparer l’expérience de classification des coiffes.

## 1. Tes responsabilités

Tu es responsable de la partie **coiffe** et de la démonstration :

1. Le service `head_cover` qui classe une image recadrée en `cap` ou `no_cap`.
2. L’expérience A/B : **A = crop visage serré**, **B = crop tête étendu**. Les deux variantes doivent utiliser les mêmes images et le même split par personne.
3. L’évaluation : accuracy, précision/rappel/F1 par classe et matrices de confusion. Le rappel de la classe `cap` est particulièrement utile pour la comparaison.
4. La démo de bout en bout, les cinq cas de test, les diapositives sur la coiffe et l’expérience A/B, et une vidéo de secours si le temps le permet.

Le détecteur, le module partagé `crops.py` et les crops visage/tête sont la responsabilité de la personne 1. Le gateway et le service masque sont la responsabilité de la personne 2. Il faut se mettre d’accord avec eux sur les formats avant de brancher les vrais modèles.

## 2. Ce qui est déjà dans ce dépôt

- `head_cover/app.py` : API FastAPI de classification, mock par défaut ; mode modèle optionnel.
- `head_cover/train.py` et `head_cover/evaluate.py` : entraînement MobileNetV2 et comparaison A/B.
- `tools/prepare_head_crops.py` : fabrique les deux variantes à partir d’un manifeste et du `crops.py` partagé.
- `mocks/services.py`, `demo.py` et `samples/test_images/` : services simulés et cinq fixtures synthétiques pour tester le flux.
- `tools/health_check.ps1` : vérifie les quatre services mock.
- `person3_work/raw/manifest_template.csv` : modèle de manifeste final.

Les fixtures de `samples/test_images/` sont des images graphiques synthétiques. Elles servent à tester les réponses des mocks, **pas** à entraîner ou mesurer un modèle de vision.

## 3. Dataset Roboflow présent dans le projet

Le dossier actuellement présent est :

```text
Surgical dataset.v9-755-images-27-02-2025.yolov8/
```

Il contient `train/`, `valid/`, `test/`, des images et annotations YOLOv8 ainsi qu’un `data.yaml`. Les classes déclarées sont `Surgical Cap` et `no-surgical-cap`, mais aussi dix autres classes. La version indique 755 images et la licence CC BY 4.0 ; conserve l’attribution Roboflow dans les livrables.

**Attention : ce dataset n’est pas directement prêt pour les scripts A/B de ce dépôt.** `train.py` attend des images déjà recadrées dans des dossiers `cap` et `no_cap`. `prepare_head_crops.py` attend un manifeste `path,label,subject_id,x,y,w,h` avec des boîtes de visage et le module `crops.py`. Le dataset exporté fournit des boîtes d’objets YOLO, pas le manifeste visage requis. Les labels « personne avec coiffe » et « absence de coiffe » doivent être inspectés et convertis correctement ; ne renomme pas simplement toutes les classes sans vérifier leurs annotations.

Avant l’entraînement A/B, il faut donc :

1. Inspecter `data.yaml` et quelques annotations YOLO sur les images.
2. Confirmer avec la personne 1 si son `crops.py` peut être utilisé et obtenir des boîtes visage adaptées.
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

Pour isoler le service de la personne 3, démarre-le en mode mock :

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
python tools/prepare_head_crops.py --manifest person3_work/raw/manifest.csv --output person3_work/variants --crops-module crops --replace
```

Entraîner les deux variantes :

```powershell
python head_cover/train.py --data person3_work/variants --variant A --output person3_work/models/head_cover_A.keras
python head_cover/train.py --data person3_work/variants --variant B --output person3_work/models/head_cover_B.keras
```

Comparer les modèles sur le test set :

```powershell
python head_cover/evaluate.py --data person3_work/variants --model-A person3_work/models/head_cover_A.keras --model-B person3_work/models/head_cover_B.keras --output person3_work/reports/framing_ab.json
```

Le rapport JSON contient les métriques et matrices de confusion. Ne présente aucun score avant la fin de l’entraînement et l’évaluation. Le dataset Roboflow tel quel ne suffit pas à lancer ces commandes : il faut d’abord le préparer comme décrit à la section 3.

## 8. Lancer le service avec un modèle entraîné

Après avoir entraîné B, lancer l’API en mode modèle :

```powershell
$env:HEAD_COVER_MODE = "model"
$env:HEAD_COVER_MODEL = "person3_work/models/head_cover_B.keras"
python -m uvicorn head_cover.app:app --reload --port 8003
```

Puis ouvre [http://127.0.0.1:8003/docs](http://127.0.0.1:8003/docs) et envoie un **crop déjà préparé en RGB** à `POST /predict`. Le service ne recadre pas l’image reçue.

## 9. Liste de contrôle pour ta livraison

- [ ] Contrat `/health` et `/predict` vérifié dans Swagger.
- [ ] Mode mock clairement identifié comme simulation.
- [ ] Dataset inspecté et conversion des annotations documentée.
- [ ] `crops.py` partagé reçu de la personne 1 ; crops A/B inspectés visuellement.
- [ ] Split sans fuite par personne, commun à A et B.
- [ ] Deux modèles entraînés et métriques testées enregistrées, ou blocages et limites expliqués honnêtement.
- [ ] Service configuré avec la variante retenue, sans remplacer des résultats manquants par des résultats mock.
- [ ] Démo, diapositives coiffe/A-B et vidéo de secours préparées si le temps le permet.

## 10. Fichiers utiles

- Protocole de collecte : `docs/collecte_donnees.md`
- Questions de soutenance : `docs/questions_soutenance.md`
- Manifeste : `person3_work/raw/manifest_template.csv`
- Service : `head_cover/app.py`
- Entraînement : `head_cover/train.py`
- Évaluation : `head_cover/evaluate.py`
- Dataset local : `Surgical dataset.v9-755-images-27-02-2025.yolov8/`
