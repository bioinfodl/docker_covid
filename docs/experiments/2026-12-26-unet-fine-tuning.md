# Faut-il garder la phase 2 de l'entraînement du U-Net ?

**Statut : phase 2 désactivée puis réactivée le 26 décembre 2026 : elle aide à reconnaître le COVID.**

## Question

Le U-Net s'entraîne en deux phases : le décodeur seul (8 epochs), puis le réseau entier avec un
pas très faible (25 epochs au plus). La seconde phase vaut-elle le temps qu'elle prend ?

## Résultats

Run Kaggle de la nuit du 25 au 26 décembre 2026, commit `9c8d146`, deux GPU T4.

| | Phase 1 | Phase 2 |
|---|---|---|
| Durée | 26 min | 2 h 11 |
| Epochs | 8 | 25 |
| Meilleur Dice de validation | 0,974 (epoch 7) | 0,977 |

La phase 2 commence par faire baisser le Dice : elle ne dépasse la phase 1 qu'à sa septième
epoch, après 37 minutes. La raccourcir à quelques epochs n'apporterait donc rien.

## Première décision

On la désactive (`segmentation.fine_tune_epochs: 0`). Elle prenait près de la moitié du run
(4 h 31). Le code reste en place : il suffit de lui redonner des epochs.

## Vérification : l'effet sur le classifieur (26 décembre)

Le Dice ne dit pas ce que ces 0,003 changent pour le classifieur. Le run suivant, sans phase 2
(commit `fe40af5`), a un Dice de validation de 0,973 et dure 1 h 33. On croise donc les modèles
des deux runs sur les 724 radios COVID du test.

| COVID reconnus au test | Classifieur `9c8d146` | Classifieur `fe40af5` |
|---|---|---|
| Testé avec les masques du dataset | 679 (93,8 %) | 660 (91,2 %) |
| Testé avec les masques du U-Net, phases 1 et 2 | 669 (92,4 %) | 644 (89,0 %) |
| Testé avec les masques du U-Net, phase 1 seule | 652 (90,1 %) | 619 (85,5 %) |

- Sans phase 2, 17 et 25 COVID de moins sont reconnus (McNemar : p = 0,0015 et p = 0,0001).
- L'accuracy bouge peu : 0,3 point de moins au plus.
- Les COVID perdus avec le second classifieur ont pourtant de bons masques : Dice moyen de 0,98.
  Le classifieur est donc sensible à de petites différences de contour.

Les deux classifieurs ont été entraînés avec les masques du dataset. Méthode : les fonctions de `compare_masks.py`, appliquées hors de Kaggle aux modèles des deux
runs. Les combinaisons déjà évaluées sur Kaggle redonnent exactement les mêmes nombres.

## Décision

On réactive la phase 2 (`segmentation.fine_tune_epochs: 25`).

**Limite :** chaque U-Net n'a été entraîné qu'une fois. Une partie de l'écart peut venir de
l'entraînement lui-même, et pas seulement de la phase 2.
