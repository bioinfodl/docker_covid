# Au test, masques du dataset ou masques du U-Net pour le classifieur ?

**Statut : décidé le 26 décembre 2026, on essaie un entraînement sur les masques du U-Net.**
Résultat de cet essai : `2026-12-27-classifier-training-masks.md`.

## Question

Le classifieur est entraîné sur des radios découpées avec les masques du dataset. En
production, une radio arrive sans masque : l'API utilise celui que prédit le U-Net. Le
classifieur perd-il en qualité à cause de cette différence ?

Dans toute cette fiche, le classifieur est **entraîné avec les masques du dataset**. Seuls les
masques utilisés **au test** changent.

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

Run Kaggle de la nuit du 25 au 26 décembre 2026, commit `9c8d146`, 4 235 images de test.

| | Testé avec les masques du dataset | Testé avec les masques du U-Net | Écart |
|---|---|---|---|
| Accuracy | 88,0 % | 88,3 % | +0,3 point |
| F1 macro | 0,881 | 0,882 | |
| Rappel COVID | 93,8 % | 92,4 % | −1,4 point (10 images sur 724) |
| Rappel Normal | 89,2 % | 90,1 % | +0,9 point |
| Rappel Viral Pneumonia | 91,4 % | 89,2 % | −2,2 points (6 images sur 269) |
| Rappel Lung Opacity | 81,8 % | 82,5 % | +0,7 point |

- Accuracy : l'écart peut s'expliquer par le hasard (McNemar : p = 0,51). 247 réponses changent,
  dans les deux sens. Aucun masque vide.
- U-Net : Dice de 0,977 sur le test (0,980 après nettoyage), contre 0,786 (0,857) au premier essai.
- Classifieur : 18 epochs, poids de la huitième. Avec les masques du dataset, 268 de ses 947
  réponses COVID sont fausses.

## Décision

À prendre. L'accuracy respecte la limite d'un point, pas le rappel COVID (1,4 point) : selon la
règle, on essaie un entraînement sur les masques du U-Net.

Réserve : la règle ne tient pas compte du hasard. Un point de rappel COVID ne représente que
7 images, et `compare_masks` ne testait pas cet écart. Un seul entraînement a été mesuré.

## Règle complétée pour le prochain run (26 décembre, avant ses résultats)

`compare_masks` fait maintenant un test de McNemar par classe (`recall_tests`). On essaie un
entraînement sur les masques du U-Net si l'accuracy ou le rappel COVID **baisse d'au moins un
point avec ces masques, et que p < 0,05** pour cette même mesure. Sinon, on garde
l'entraînement actuel.

- Les autres classes sont notées, mais ne décident pas : tester quatre classes multiplie les
  chances de trouver un écart par hasard.
- Un écart non significatif ne prouve pas l'absence de perte : avec 724 radios COVID, une petite
  baisse peut passer inaperçue.

## Résultats du run suivant et décision (26 décembre)

Run Kaggle du 26 décembre 2026, commit `fe40af5`, U-Net entraîné sans sa phase 2.

| | Testé avec les masques du dataset | Testé avec les masques du U-Net | Écart | p |
|---|---|---|---|---|
| Accuracy | 90,2 % | 89,7 % | −0,4 point | 0,24 |
| Rappel COVID | 91,2 % | 85,5 % | −5,7 points | 3 × 10⁻⁸ |
| Rappel Normal | 93,2 % | 93,3 % | +0,1 point | 0,91 |
| Rappel Viral Pneumonia | 95,5 % | 92,6 % | −3,0 points | 0,02 |
| Rappel Lung Opacity | 83,1 % | 85,5 % | +2,3 points | 0,004 |

Le rappel COVID baisse de plus d'un point, avec p < 0,05 : **on essaie un entraînement sur les
masques du U-Net.**

L'arrêt de la phase 2 explique une partie de la baisse, pas tout : avec le U-Net du run précédent,
ce même classifieur perd encore 2,2 points (p = 0,01). Voir `2026-12-26-unet-fine-tuning.md`.

## Premier essai, non concluant (25 décembre)

Run Kaggle du 25 décembre 2026, commit `3408fc9`, 4 235 images de test.

| | Testé avec les masques du dataset | Testé avec les masques du U-Net |
|---|---|---|
| Accuracy | 83,8 % | 62,2 % |
| F1 macro | 0,816 | 0,543 |
| Rappel COVID | 52,2 % | 46,4 % |
| Rappel Normal | 92,6 % | 58,1 % |
| Rappel Viral Pneumonia | 86,6 % | 19,7 % |
| Rappel Lung Opacity | 87,0 % | 88,2 % |

Écart d'accuracy : 21,5 points (McNemar : p < 10⁻¹⁶⁰). Aucun masque vide.

Aucune décision : les deux modèles de ce run sont défaillants, la règle ne s'applique donc pas encore.

- **U-Net** : Dice de 0,79 sur le test (0,86 après nettoyage). Dans le modèle enregistré, une
  couche du décodeur (`conv2d_5`) a tous ses canaux à zéro : les étages profonds n'influencent
  plus le masque. Le décodeur n'a pas de normalisation, et ses activations ont explosé.
- **Classifieur** : arrêté à l'epoch 7, il garde les poids de la deuxième. La même
  configuration, relancée le même jour, atteint 89,0 %.
