# Livrables de la personne 1

Ce dossier regroupe le détecteur de visages, le module d'identité, les checkpoints et les résultats exportés de Colab.

- `detector_service.py` : API `GET /health` et `POST /detect`.
- `checkpoints/best.pt` : modèle de détection entraîné.
- `crops.py` : version du module de crops utilisée par ce service.
- `identity.py` : reconnaissance d'identité pour l'intégration au gateway.
- `outputs/` : métriques, courbes et exemples exportés.

Pour démarrer le détecteur, ouvrir PowerShell dans ce dossier, définir `DETECTOR=scratch` et `DETECTOR_CKPT=checkpoints\best.pt`, puis lancer `python -m uvicorn detector_service:app --host 127.0.0.1 --port 8001`.

Le flux destiné à la personne 3 est décrit dans `../person3_work/README.md`.
