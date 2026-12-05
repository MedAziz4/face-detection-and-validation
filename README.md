# SurgiGuard — analyse du visage et de la coiffe chirurgicale

SurgiGuard est un prototype de vision par ordinateur qui relie deux composants :

1. **Personne 1** détecte et encadre les visages dans une image.
2. **Personne 3** classe chaque crop de tête en `cap` ou `no_cap`.

Une interface Next.js permet d’importer une image, de voir les cadres renvoyés par le détecteur et de consulter les classifications masque et coiffe. Le projet contient aussi des APIs FastAPI, des outils de préparation des crops, des modèles et un flux de démonstration mock.

> **Limite d’usage :** ce projet est un démonstrateur de recherche. Il ne remplace pas le contrôle d’un professionnel de santé et ne doit pas servir seul à prendre une décision clinique.

## Architecture

```text
projet_computer_vision/
├── frontend/                 Interface Next.js, français/anglais/arabe
│   └── app/api/              Routes serveur qui relaient les images aux APIs
├── person1_results/          Détecteur de visages et livrables de la personne 1
│   ├── detector_service.py   API FastAPI du détecteur, port 8001
│   ├── detector_lib.py       Modèle scratch et inférence
│   ├── checkpoints/best.pt   Checkpoint du détecteur
│   └── crops.py              Géométrie de recadrage partagée
├── head_cover/               Service et code de classification de la personne 3
│   ├── app.py                API FastAPI, /health et /predict, port 8003
│   ├── train.py              Entraînement d’une variante A ou B
│   └── evaluate.py           Évaluation comparative A/B
├── mask/                     Classificateur indépendant mask/no_mask
│   ├── app.py                API FastAPI, /health et /predict, port 8002
│   ├── train.py              Entraînement MobileNetV2
│   └── evaluate.py           Évaluation sur un test set tenu à l’écart
├── person3_work/             Données, modèles et rapports de la partie coiffe
│   ├── raw/                  Images et fichiers CSV de préparation
│   ├── variants/             Crops A/B répartis en train/validation/test
│   ├── models/               Modèles Keras entraînés
│   ├── reports/              Métriques, contacts et résultats
│   └── notebooks/            Notebook Colab pour réentraîner B en 224×224
├── tools/                    Création de manifeste et préparation de crops
├── mocks/                    Services simulés pour tester l’intégration
├── samples/                  Images de démonstration pour les mocks
├── tests/                    Tests Python
├── crops.py                  Copie partagée du module de crops
├── demo.py                   Démonstration du flux mock
├── requirements.txt          Dépendances Python principales
└── requirements-media.txt    Dépendances optionnelles pour les médias
```

### Flux de l’application

```text
Navigateur
   │ image
   ▼
Next.js : /api/detect ──► Personne 1 : POST /detect (8001)
   │                         renvoie les boîtes [x, y, largeur, hauteur]
   │ crop de visage préparé dans le navigateur
   ├── crop de tête ───────► Next.js : /api/classify ─────► Personne 3 (8003)
   │                                                          cap/no_cap
   └── crop de visage ─────► Next.js : /api/mask-classify ─► Mask (8002)
                                                              mask/no_mask
```

Le détecteur doit être lancé avec le modèle `scratch` pour que les boîtes viennent du checkpoint de la personne 1. Le service de coiffe peut fonctionner en mode `mock` ou `model`; l’intégration Colab lance les deux classificateurs en mode `model`.

## Éléments nécessaires

- Windows avec PowerShell, ou un environnement Linux/macOS équivalent.
- Python et Node.js. L’interface Next.js demande Node.js 20.9 ou plus récent.
- Le checkpoint du détecteur : `person1_results/checkpoints/best.pt`.
- Le modèle de coiffe : par exemple `person3_work/models/head_cover_B.keras` ou `head_cover_B_224.keras`.
- Des données préparées en crops pour entraîner une variante A/B.

Les modèles entraînés et les images de données ne sont pas automatiquement récupérés par Git s’ils ne sont pas inclus dans le dépôt. Vérifie leur présence avant de démarrer les services.

## Exécuter l’interface complète dans Google Colab

Ouvre `colab_full_ui.ipynb` dans Colab, sélectionne un runtime GPU puis exécute les cellules dans l’ordre. Le notebook :

- clone le dépôt GitHub ;
- charge le détecteur, le modèle de coiffe et le modèle mask/no_mask ;
- démarre les APIs sur les ports 8001, 8002 et 8003 ;
- lance Next.js sur le port 3000 ;
- crée un tunnel Cloudflare temporaire vers l’interface.

Le modèle local `artifacts/mask/mask_classifier.keras` est utilisé s’il est inclus dans le dépôt cloné. Sinon, le notebook propose de téléverser le `.keras` depuis ton ordinateur dans le runtime Colab. Le fichier téléversé disparaît lorsque le runtime est réinitialisé; il faudra le téléverser à nouveau. Le notebook démarre ensuite le détecteur réel, le modèle réel de coiffe et le modèle réel de masque; les prédictions mask/no_mask et cap/no_cap s’affichent ensemble pour chaque visage. Le tunnel Cloudflare fournit une URL publique temporaire : n’envoie que des images que tu es autorisé à traiter et évite les photos identifiables si les règles de consentement ne le permettent pas.

## Tester les backends avec la caméra dans Colab

Pour tester les modèles sans l’interface web, ouvre `colab_backend_camera_test.ipynb` pour une capture webcam ou `colab_backend_upload_test.ipynb` pour téléverser des photos. Les deux notebooks démarrent seulement les trois APIs et envoient `face_crop` au classificateur mask/no_mask et `head_crop` au classificateur cap/no_cap, avec les mêmes géométries que celles utilisées pour préparer les données. Le modèle de masque est téléversé directement dans le runtime s’il est absent du dépôt. Pour la coiffe, les notebooks privilégient `head_cover_B_224.keras`; s’il est absent, ils affichent un avertissement et utilisent le modèle entraîné disponible `head_cover_B.keras`. Aucun montage Drive, tunnel public ni mode mock n’est utilisé.

## Installation Windows

Ouvre PowerShell dans le dossier du projet :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch
```

Si PowerShell bloque l’activation de l’environnement, utilise directement son Python :

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install torch
```

Pour l’accélération GPU de PyTorch, installe la version correspondant à ta carte et à ta configuration depuis le sélecteur officiel PyTorch. TensorFlow sous Windows natif peut fonctionner sur CPU; le notebook Colab du projet est prévu pour entraîner le modèle de coiffe sur GPU.

## Lancer l’application complète avec les vrais modèles

Garde **quatre fenêtres PowerShell** ouvertes : une pour chaque API et une pour Next.js. Dans chaque fenêtre, les commandes suivantes restent actives jusqu’à `Ctrl+C`.

### 1. Détecteur de visages — personne 1

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision\person1_results
$env:DETECTOR = "scratch"
$env:DETECTOR_CKPT = "checkpoints\best.pt"
python -m uvicorn detector_service:app --host 127.0.0.1 --port 8001
```

### 2. Classificateur de coiffe — personne 3

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
$env:HEAD_COVER_MODE = "model"
$env:HEAD_COVER_MODEL = "C:\Users\MSI\Desktop\projet_computer_vision\person3_work\models\head_cover_B.keras"
python -m uvicorn head_cover.app:app --host 127.0.0.1 --port 8003
```

Si ton modèle s’appelle `head_cover_B_224.keras`, remplace le chemin de `HEAD_COVER_MODEL` par celui de ce fichier.

### 3. Classificateur mask/no_mask

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
$env:MASK_MODE = "model"
$env:MASK_MODEL = "artifacts\mask\mask_classifier.keras"
python -m uvicorn mask.app:app --host 127.0.0.1 --port 8002
```

### 4. Interface Next.js

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision\frontend
npm install
npm run dev
```

Ouvre [http://localhost:3000](http://localhost:3000), importe une image et lance l’analyse. L’interface est disponible en français, anglais et arabe, avec un thème clair ou sombre. Les URLs des deux APIs peuvent être redéfinies dans `frontend/.env.local` à partir de `frontend/.env.example`.

### Vérifier que les APIs répondent

Dans une quatrième fenêtre PowerShell :

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8002/health
Invoke-RestMethod http://127.0.0.1:8003/health
```

Pour le service coiffe, le health check affiche notamment `mode`, `image_size` et `preprocessing`. En mode modèle, vérifie que `mode` vaut `model`. L’API adapte la taille d’entrée à celle attendue par le modèle et évite de répéter le prétraitement lorsque celui-ci est déjà intégré au modèle.

Les pages Swagger sont également disponibles ici :

- Détecteur : [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)
- Coiffe : [http://127.0.0.1:8003/docs](http://127.0.0.1:8003/docs)

## Mode mock et démonstration simulée

Pour tester l’interface sans charger un modèle de coiffe, démarre le service de la personne 3 ainsi :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
$env:HEAD_COVER_MODE = "mock"
python -m uvicorn head_cover.app:app --host 127.0.0.1 --port 8003
```

Le mock renvoie toujours `cap` avec une confiance de `0.5`. Il confirme seulement que le flux HTTP fonctionne; ce n’est **pas** une prédiction du vrai modèle.

Le dépôt contient aussi une démo des quatre services mock (détection, masque, coiffe et gateway) :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
python tools/run_mock_demo.py
```

Cette démonstration est indépendante de la page Next.js et n’évalue pas la précision des modèles réels.

## Données et entraînement de la coiffe

### Structure attendue pour l’entraînement

Le script d’entraînement lit les images par dossiers de classe. Pour la variante B, il faut cette structure :

```text
person3_work/variants/variant_B/
├── train/
│   ├── cap/
│   └── no_cap/
├── validation/
│   ├── cap/
│   └── no_cap/
└── test/
    ├── cap/
    └── no_cap/
```

La variante A a la même structure sous `variant_A/`. Toutes les images d’une même personne doivent rester dans une seule partition pour éviter que des images presque identiques se retrouvent à la fois dans l’entraînement et le test.

### Préparation des crops A/B

Le dataset Roboflow présent à la racine contient des annotations YOLO d’objets. Il n’est pas directement au format attendu par le classificateur et ne fournit pas les identifiants de personnes requis pour un split par sujet.

Le manifeste doit fournir les colonnes suivantes :

```text
path,label,subject_id,x,y,w,h
```

Les labels sont `cap` et `no_cap`; `x,y,w,h` sont les coordonnées de la boîte visage en pixels. Avant de générer les crops, il faut vérifier les annotations, renseigner les identifiants anonymes cohérents des personnes et corriger les images ambiguës. Le détecteur trouve les visages, mais ne peut pas attribuer les classes de coiffe ni déterminer l’identité des personnes.

Depuis la racine du projet, après avoir complété et vérifié le CSV :

```powershell
python tools/build_manifest_from_detector.py --input person3_work/raw/labels.csv --output person3_work/raw/manifest.csv
python tools/prepare_head_crops.py --manifest person3_work/raw/manifest.csv --output person3_work/variants --crops-module crops --replace
```

La première commande nécessite que l’API de la personne 1 tourne sur le port 8001. Vérifie visuellement les crops générés avant l’entraînement.

### Réentraîner sur Google Colab en 224×224

Le notebook complet est `person3_work/notebooks/head_cover_B_224_colab.ipynb`. Il se connecte à Drive, contrôle les partitions, entraîne B avec MobileNetV2, évalue le test set et sauvegarde le modèle ainsi que le rapport de métriques.

Dans Google Drive, place les données à l’emplacement attendu par défaut :

```text
MyDrive/SurgiGuard/variants/variant_B/{train,validation,test}/{cap,no_cap}/
```

Ouvre le notebook dans Colab, choisis un runtime GPU si disponible, connecte Google Drive et exécute les cellules dans l’ordre. Les fichiers produits sont :

```text
MyDrive/SurgiGuard/head_cover_B_224.keras
MyDrive/SurgiGuard/head_cover_B_224_metrics.json
```

Télécharge le `.keras` depuis Drive vers `person3_work/models/` sur le PC, puis indique son chemin dans `HEAD_COVER_MODEL` avant de relancer l’API.

La résolution 224×224 ne garantit pas à elle seule une meilleure précision. Consulte les métriques du test et vérifie la qualité des labels, le cadrage des crops et le nombre d’images par classe.

## Endpoints

| Service | Méthode et chemin | Fonction |
| --- | --- | --- |
| Personne 1, port 8001 | `GET /health` | État et nom du détecteur |
| Personne 1, port 8001 | `POST /detect` | Détecte et renvoie les boîtes de visage |
| Personne 3, port 8003 | `GET /health` | Mode, taille d’entrée et prétraitement |
| Personne 3, port 8003 | `POST /predict` | Classe un crop en `cap` ou `no_cap` |

Le score sigmoid de la coiffe représente `no_cap`; le seuil actuel est `0.5`. `cap` signifie que le modèle prédit une coiffe, `no_cap` qu’il n’en détecte pas. Une confiance élevée ne remplace pas une vérification humaine.

## Tests et vérifications

Pour lancer les tests Python présents dans le dépôt :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
python -m pip install pytest
python -m pytest
```

Pour vérifier la compilation de l’interface :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision\frontend
npm run build
```

Un test des mocks, une compilation Next.js ou une réponse `200` des APIs ne prouvent pas que le modèle réel est précis. Pour évaluer la classification, utilise des images annotées indépendantes dans la partition test.

## Modèles et artefacts

- Détecteur personne 1 : `person1_results/checkpoints/best.pt`.
- Classificateur de coiffe : `person3_work/models/head_cover_B.keras` ou le modèle Colab `head_cover_B_224.keras`.
- Métriques et captures : `person1_results/outputs/` et `person3_work/reports/`.
- Documentation par composant : `person1_results/README.md`, `person3_work/README.md`, `frontend/README.md`.

Les fichiers de données peuvent être volumineux et soumis à des conditions de licence. Le dataset Roboflow doit conserver son attribution CC BY 4.0; ne publie pas d’images ou de modèles si leur licence ou leur autorisation ne le permet pas.
