# SurgiGuard — interface Next.js

Interface de démonstration du projet de contrôle visuel des coiffes chirurgicales. Le navigateur envoie l'image aux routes serveur Next.js, qui appellent les deux APIs FastAPI locales. Le navigateur n'a donc pas besoin d'accéder directement aux ports Python. L'interface propose le français, l'anglais et l'arabe, un thème clair ou sombre, un état de connexion des APIs, une animation de chargement en étapes et l'affichage du cadre réel renvoyé par le détecteur de la personne 1.

L'interface propose les langues français, anglais et arabe, un thème clair ou sombre, une disposition adaptée au mobile et une animation d'analyse avec étapes. Le cadre rouge affiché sur l'image provient des boîtes renvoyées par le détecteur entraîné de la personne 1. Le témoin en haut vérifie périodiquement que les deux APIs sont disponibles.

Le détecteur doit utiliser `DETECTOR=scratch` pour charger le vrai modèle de la personne 1. Le service coiffe doit être lancé en `HEAD_COVER_MODE=model` avec un modèle entraîné pour afficher une prédiction réelle ; `mock` reste une simulation clairement identifiée.

## Lancer l'interface

Prérequis : Node.js 20.9 ou plus récent.

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision\frontend
npm install
npm run dev
```

Ouvre ensuite http://localhost:3000.

## Lancer les APIs

Dans une autre fenêtre PowerShell, lancer le détecteur réel de la personne 1 :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision\person1_results
$env:DETECTOR = "scratch"
$env:DETECTOR_CKPT = "checkpoints\best.pt"
python -m uvicorn detector_service:app --host 127.0.0.1 --port 8001
```

Dans une troisième fenêtre, lancer le service coiffe. Le mode mock permet de tester l'interface sans entraîner le classificateur :

```powershell
cd C:\Users\MSI\Desktop\projet_computer_vision
$env:HEAD_COVER_MODE = "mock"
python -m uvicorn head_cover.app:app --host 127.0.0.1 --port 8003
```

L'interface recadre chaque tête avec la même géométrie que le projet (`HEAD_UP=0.40`, `HEAD_SIDE=0.10`) puis envoie ce crop à `/predict`. Quand le modèle B est entraîné, remplacer le mode mock par :

```powershell
$env:HEAD_COVER_MODE = "model"
$env:HEAD_COVER_MODEL = "C:\Users\MSI\Desktop\projet_computer_vision\person3_work\models\head_cover_B.keras"
python -m uvicorn head_cover.app:app --host 127.0.0.1 --port 8003
```

Les URLs des services peuvent être modifiées dans `.env.local` en copiant `.env.example`. Le résultat `cap` signifie qu'une coiffe est détectée ; `no_cap` déclenche une vérification. En mode mock, le classificateur renvoie toujours une réponse simulée.
