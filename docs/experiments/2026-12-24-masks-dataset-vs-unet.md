# Masques du dataset ou masques du U-Net pour le classifieur ?

**Statut : mesuré le 25 décembre 2026, non concluant (U-Net défaillant). À refaire.**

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

Run Kaggle du 25 décembre 2026, commit `3408fc9`, 4 235 images de test.

| | Masques du dataset | Masques du U-Net |
|---|---|---|
| Accuracy | 83,8 % | 62,2 % |
| F1 macro | 0,816 | 0,543 |
| Rappel COVID | 52,2 % | 46,4 % |
| Rappel Normal | 92,6 % | 58,1 % |
| Rappel Viral Pneumonia | 86,6 % | 19,7 % |
| Rappel Lung Opacity | 87,0 % | 88,2 % |

Écart d'accuracy : 21,5 points (McNemar : p < 10⁻¹⁶⁰). Aucun masque vide.

## Décision

Aucune : les deux modèles de ce run sont défaillants, la règle ne s'applique donc pas encore.

- **U-Net** : Dice de 0,79 sur le test (0,86 après nettoyage). Dans le modèle enregistré, une
  couche du décodeur (`conv2d_5`) a tous ses canaux à zéro : les étages profonds n'influencent
  plus le masque. Le décodeur n'a pas de normalisation, et ses activations ont explosé.
- **Classifieur** : arrêté à l'epoch 7, il garde les poids de la deuxième. La même
  configuration, relancée le même jour, atteint 89,0 %.

À refaire une fois les deux corrigés.
