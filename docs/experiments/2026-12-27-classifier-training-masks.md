# Faut-il entraîner le classifieur sur les masques du U-Net ?

**Statut : prêt à lancer, pas encore mesuré.**

## Question

Le classifieur apprend sur des radios découpées avec les masques du dataset, alors que l'API
utilise ceux du U-Net. Il y perd du rappel COVID (`2026-12-24-masks-dataset-vs-unet.md`).
Fait-il mieux s'il apprend directement sur des masques du U-Net ?

## Méthode

- Script `trainer/scripts/compare_train_masks.py`, après `dvc repro` (sur Kaggle :
  `COMPARE_TRAIN_MASKS=1`).
- **Deux U-Nets auxiliaires.** Un U-Net dessine de meilleurs masques sur les radios qu'il a
  apprises que sur une nouvelle. Les radios d'entraînement sont donc coupées en deux moitiés,
  et chacune reçoit les masques du U-Net entraîné sur l'autre. Une radio et ses variantes
  restent ensemble, et chaque classe est partagée également.
- **Test.** Ses radios ne servent à aucun entraînement. Leurs masques viennent du U-Net du
  pipeline, celui de l'API.
- **6 classifieurs** : masques du dataset ou du U-Net, pour les seeds 42, 43 et 44. À seed
  égale, ils partagent les mêmes images de validation.
- Tous sont notés avec des masques de U-Net, comme dans l'API.
- Une radio dont le masque prédit est vide est retirée des deux côtés de l'entraînement. Leur
  nombre est noté (`left_out_images`).
- Les modèles d'essai ne sont pas envoyés sur DagsHub, et ceux du pipeline ne changent pas.

## Règle de décision, fixée avant les résultats

On adopte les masques du U-Net si, **sur la validation** :

- le rappel COVID est meilleur pour les 3 seeds ;
- et l'accuracy moyenne ne perd pas plus d'un point.

Sinon, on garde l'entraînement actuel. Les scores de test sont notés, mais ne décident pas.

## Limites

- Chaque U-Net auxiliaire n'apprend que sur la moitié des radios : ses masques sont sans doute
  un peu moins bons que ceux du U-Net de l'API.
- La validation favorise légèrement les masques du U-Net : elle sert aussi à choisir la
  meilleure epoch, et seul ce classifieur l'a alors vue avec ces mêmes masques. Si le test
  contredit la validation, il faudra en tenir compte avant de modifier le pipeline.
- Trois seeds détectent un effet net, pas un petit écart.

## Résultats

À venir.
