# Masques du dataset ou masques du U-Net pour le classifieur ?

**Statut : protocole écrit, résultats à venir (premier entraînement complet).**

## Question

Le classifieur est entraîné sur des radios découpées avec les masques du dataset. En
production, une radio arrive sans masque : l'API utilise celui que prédit le U-Net. Le
classifieur perd-il en qualité à cause de cette différence ?

## Méthode

- Stage DVC `compare_masks` (`trainer/scripts/compare_masks.py`).
- Le même classifieur est évalué deux fois sur les mêmes images de test : avec les masques
  du dataset, puis avec ceux du U-Net, calculés comme dans `segmentation-service`.
- Une image dont le masque prédit est vide compte comme une erreur, car l'API ne pourrait
  pas y répondre.
- Mesures : accuracy, F1 macro, rappel par classe, et test de McNemar (les deux évaluations
  portent sur les mêmes images).

## Règle de décision, fixée avant les résultats

| Résultat | Décision |
|---|---|
| Moins d'un point d'écart, en accuracy comme en rappel COVID | On garde l'entraînement actuel |
| Au moins un point d'écart sur l'une des deux | On essaie un entraînement sur les masques du U-Net |

Dans le second cas, le U-Net ne doit pas produire les masques d'images qu'il a vues à
l'entraînement : ils seraient meilleurs que ceux d'une nouvelle radio.

## Résultats

À compléter à partir de `outputs/mask_comparison.json` : commit, date, durée, scores.

## Décision

À compléter.
