# Faut-il garder le miroir horizontal dans l'augmentation ?

**Statut : protocole écrit, résultats à venir.**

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

À compléter à partir de `outputs/flip_comparison.json` : commit, date, durée, scores.

## Décision

À compléter.
