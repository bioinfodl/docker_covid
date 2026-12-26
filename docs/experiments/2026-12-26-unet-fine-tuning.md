# Faut-il garder la phase 2 de l'entraînement du U-Net ?

**Statut : décidé le 26 décembre 2026, phase 2 désactivée.**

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

## Décision

On la désactive (`segmentation.fine_tune_epochs: 0`). Elle prenait près de la moitié du run
(4 h 31). Le code reste en place : il suffit de lui redonner des epochs.

## Ce qui n'est pas mesuré

- L'effet de ces 0,003 de Dice sur les réponses du classifieur. L'étape `compare_masks` du
  prochain run le dira : au run précédent, les masques du U-Net ne changeaient pas l'accuracy.
- Une seule mesure, avec une seule seed.
