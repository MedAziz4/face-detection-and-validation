# Organisation du projet

Les fichiers de chaque personne et les éléments communs sont regroupés par rôle.

```text
projet_computer_vision/
├── person1_results/                  # personne 1 : détecteur, identité, checkpoint et résultats
├── person3_work/                     # personne 3 : images, manifeste, crops, modèles et rapports
├── head_cover/                       # code de service, entraînement et évaluation de la personne 3
├── frontend/                         # interface Next.js
├── tools/                            # scripts communs et pont entre les personnes 1 et 3
├── mocks/                            # services simulés pour la démo
├── data/                             # données communes au projet, si besoin
├── Surgical dataset.../              # dataset Roboflow d'origine
├── samples/                          # images synthétiques de démo et tests
├── docs/                             # consignes, collecte et présentation
├── tests/                            # tests logiciels
├── crops.py                          # module partagé utilisé par les commandes existantes
├── demo.py                           # démo console complète
├── requirements.txt                  # dépendances Python
└── README.md                         # guide principal
```

Le code exécutable reste dans `head_cover/` et `tools/` pour que les commandes déjà documentées continuent de fonctionner. Les données et livrables de la personne 3 sont regroupés dans `person3_work/`. Les seuls fichiers laissés à la racine sont les points d'entrée, la configuration et le module partagé.

La présentation de la personne 3 est rangée dans `docs/presentation_personne3.pdf`.
