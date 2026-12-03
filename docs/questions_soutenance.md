# Questions probables du jury — personne 3

**Pourquoi MobileNetV2 ?**  
Le plan demande un modèle léger adapté à un petit dataset. Le backbone ImageNet reste gelé et seule la tête binaire est entraînée, ce qui limite le coût et le risque de surapprentissage.

**Pourquoi comparer deux cadrages ?**  
Le crop visage serré peut couper la coiffe. Le crop tête ajoute la zone au-dessus de la boîte visage. A et B reçoivent les mêmes images et le même split groupé par personne pour isoler l'effet du cadrage.

**Quel cadrage gagne ?**  
À mesurer sur le test set. Aucun résultat n'est annoncé tant que les images annotées et l'entraînement ne sont pas disponibles.

**Comment éviter une fuite entre entraînement et test ?**  
Le split se fait par subject_id, puis est réutilisé pour A et B. Les images d'une même personne restent dans une partition unique.

**Le score est-il une probabilité ?**  
C'est un score sigmoid proche d'une probabilité, pas une probabilité calibrée. Le seuil de décision initial est 0,5.

**Que montre la démo actuelle ?**  
Elle montre le contrat et le flux de mocks. Le détecteur, l'identité et les classifieurs simulés ne démontrent aucune performance de vision.

**Quelles sont les limites ?**  
Le dataset clinique, les évaluations sur les crops du détecteur et la validation avec des images consenties restent à faire. Les angles, la lumière et la variété des coiffes peuvent dégrader les scores.

**Comment traiter les données personnelles ?**  
Obtenir un consentement explicite, limiter le stockage, garder les photos localement et supprimer les données après la période convenue.
