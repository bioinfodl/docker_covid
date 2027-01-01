# InceptionV3 pré-entraîné fait-il mieux que le petit CNN ?

**Statut : code prêt et testé le 1er janvier 2027, comparaison pas encore lancée. Règle de
décision à valider avant le lancement.**

## Question

Le classifieur actuel est un petit CNN appris de zéro. Le projet avait aussi essayé InceptionV3,
pré-entraîné sur ImageNet, mais sur 2 000 images et avec une autre préparation : ses scores ne sont
pas comparables à ceux du pipeline actuel. Que donne-t-il dans les mêmes conditions que le CNN ?

## Les deux classifieurs

| | CNN actuel | InceptionV3 |
|---|---|---|
| Paramètres | 423 172 | 21 810 980 (52 fois plus) |
| Point de départ | Poids aléatoires | Poids ImageNet |
| Taille du fichier, avant entraînement | 1 Mio | 84 Mio |
| Prédiction et Grad-CAM sur CPU, par image | 114 ms | 312 ms |

Temps mesurés sur un poste local, le même pour les deux : seul leur rapport compte.

L'API accepterait InceptionV3 sans modification : mêmes images en entrée (256 × 256, valeurs de
−1 à 1), et Grad-CAM fonctionne.

## Méthode

- Script `trainer/scripts/compare_pretrained.py`, après `dvc repro` (sur Kaggle :
  `COMPARE_PRETRAINED=1`).
- **6 entraînements** : les deux classifieurs, pour les seeds 42, 43 et 44.
- **Mêmes images.** À seed égale, les deux partagent les mêmes radios d'entraînement et de
  validation. Masques d'entraînement et de validation : ceux des U-Nets auxiliaires. Masques de
  test : ceux du U-Net final, comme dans l'API.
- **Mêmes réglages** : augmentation, 4 passages par epoch, batch de 32, poids des classes, 30 epochs
  au plus, arrêt après 10 epochs sans progrès.
- **Apprentissage d'InceptionV3 en deux phases** : 2 epochs où seule la dernière couche apprend (taux
  0,001), puis tout le réseau avec un taux plus faible (0,0001). Ses couches de normalisation
  restent figées, comme le recommande Keras pour affiner un réseau pré-entraîné.
- Les modèles d'essai ne sont pas envoyés sur DagsHub, et celui du pipeline ne change pas.

## Règle de décision, proposée avant les résultats

On adopte InceptionV3 si, **sur la validation** :

- le F1 macro est meilleur pour les 3 seeds ;
- le gain moyen est d'au moins un point, car le modèle est bien plus lourd et plus lent ;
- le rappel COVID moyen ne baisse pas.

Sinon, on garde le CNN. Les scores de test sont notés, mais ne décident pas.

## Limites

- Les taux d'apprentissage d'InceptionV3 sont des valeurs usuelles, pas optimisées ici. Un échec
  voudrait dire « pas mieux avec ces réglages ».
- L'objectif de latence de l'API (US-15) n'est déjà pas atteint : adopter InceptionV3 l'éloignerait.
- Trois seeds détectent un effet net, pas un petit écart.

## Résultats

À compléter après le run.
