# Faut-il garder le miroir horizontal dans l'augmentation ?

**Statut : mesuré le 25 décembre 2026.**

## Question

L'augmentation retourne une radio sur deux de gauche à droite. Le cœur se retrouve alors du
mauvais côté, ce qui n'arrive presque jamais en réalité. Ces images aident-elles quand même
le classifieur ?

## Méthode

- Script `trainer/scripts/compare_flip.py`, après `dvc repro` (sur Kaggle : `COMPARE_FLIP=1`).
- 6 entraînements du classifieur : avec et sans miroir, pour les seeds 42, 43 et 44.
- À seed égale, les deux entraînements partagent les mêmes images de validation. Seul le
  miroir change.
- Le U-Net n'est pas concerné, et les modèles d'essai ne sont pas envoyés sur DagsHub.

## Règle de décision, fixée avant les résultats

La décision se prend sur la validation. Les scores de test sont notés, mais ne décident pas.

| Accuracy de validation | Décision |
|---|---|
| Meilleure avec le miroir pour les 3 seeds | On le garde |
| Tout autre résultat | On le retire : sans gain net, on préfère des images réalistes |

Limite : trois seeds détectent un effet net, pas un écart de quelques dixièmes de point.

## Résultats

Run Kaggle du 25 décembre 2026, commit `3408fc9`, 2 h 18 pour les 6 entraînements.

| Seed | Validation avec | Validation sans | Test avec | Test sans |
|---|---|---|---|---|
| 42 | 88,8 % | **90,6 %** | 89,0 % | 90,0 % |
| 43 | **89,9 %** | 86,9 % | 90,3 % | 86,3 % |
| 44 | 89,4 % | **90,4 %** | 88,8 % | 89,5 % |
| Moyenne | 89,4 % | 89,3 % | 89,4 % | 88,6 % |

## Décision

Selon la règle fixée, on retire le miroir : il ne gagne que pour une seed sur trois, avec
+0,08 point en moyenne sur la validation.

Le résultat veut dire « pas d'effet visible », pas « le miroir est mauvais ». Le hasard pèse
plus que le miroir : à seed et réglages identiques, l'entraînement principal du même run
s'est arrêté à l'epoch 7 avec 83,8 % sur le test, contre 89,0 % ici.

Appliqué au classifieur (`train.flip_horizontal: false`). Le U-Net, non testé, garde le miroir.
