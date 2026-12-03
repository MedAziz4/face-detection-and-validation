# Collecte des images coiffe

Le plan vise au moins 100 images par classe. Le dépôt ne contient aucune photo, et aucun visage ne doit être collecté ou réutilisé sans consentement explicite.

## Consignes

- Classes binaires : cap (casquette, calot ou coiffe cible) et no_cap. Exclure les hairnets de cette version.
- Viser au moins 100 images dans chaque classe, avec plusieurs personnes, distances de porte, angles, éclairages et couleurs de coiffe.
- Utiliser des identifiants de sujets pseudonymisés, sans noms ni métadonnées personnelles dans les chemins.
- Enregistrer la boîte visage en pixels x,y,w,h dans manifest.csv. Utiliser une convention cohérente et faire vérifier un échantillon d'annotations.
- Recueillir le consentement et fixer la durée de conservation/suppression avant la prise de vue.
- Garder les originaux en stockage local à accès restreint. Ne pas publier les visages.

## Répartition et contrôle

Le script fait un split déterministe groupé par subject_id (70/15/15) et utilise le même split.csv pour A et B. Il exige que les deux classes apparaissent dans chaque partition. Après génération, inspecter les crops B de plusieurs coiffes et vérifier que la coiffe reste visible. Un split très petit n'est qu'une estimation préliminaire.
