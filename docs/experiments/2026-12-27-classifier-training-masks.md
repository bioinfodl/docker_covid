# Faut-il entraîner le classifieur sur les masques du U-Net ?

**Statut : mesuré le 27 décembre 2026. Le pipeline entraîne maintenant le classifieur avec les
masques du U-Net.**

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

On adopte les masques du U-Net pour l'entraînement si, **sur la validation** :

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

Run Kaggle du 27 décembre 2026, commit `a25785a`, 9 h 31 pipeline compris. À la
validation comme au test, tous les classifieurs reçoivent des masques de U-Net. Seuls les masques
d'entraînement changent.

| | Seed | Rappel COVID, entraîné sur masques du dataset | Rappel COVID, entraîné sur masques du U-Net | Accuracy, entraîné sur dataset | Accuracy, entraîné sur U-Net |
|---|---|---|---|---|---|
| **Validation** | 42 | 78,6 % | **88,5 %** | 88,2 % | **90,2 %** |
| | 43 | 73,7 % | **82,3 %** | 88,4 % | **88,8 %** |
| | 44 | 76,3 % | **88,9 %** | 88,6 % | **89,6 %** |
| | Moyenne | 76,2 % | **86,6 %** | 88,4 % | **89,5 %** |
| **Test** | 42 | 79,8 % | **88,8 %** | 89,0 % | **89,7 %** |
| | 43 | 79,3 % | **85,2 %** | 88,7 % | **88,8 %** |
| | 44 | 74,3 % | **88,8 %** | 88,0 % | **89,2 %** |
| | Moyenne | 77,8 % | **87,6 %** | 88,6 % | **89,2 %** |

- **Contrepartie** : sur le test, la précision COVID passe en moyenne de 85,2 à 82,5 %. Le F1
  macro monte pour les 3 seeds (de 87,7 à 89,1 % en moyenne).
- **U-Nets auxiliaires** : Dice de 0,974 et 0,975 sur leur validation, contre 0,977 pour celui du
  pipeline. Apprendre sur la moitié des radios leur coûte donc peu.
- Aucun masque vide : aucune radio écartée.

## Décision

Selon la règle fixée, **on adopte les masques du U-Net pour l'entraînement** : le rappel COVID est meilleur pour les
3 seeds et l'accuracy ne baisse pas. Le test va dans le même sens.

**L'ampleur du gain reste incertaine.** Dans le même run, le classifieur du pipeline, entraîné sur
les masques du dataset avec la seed 42 et les mêmes réglages, atteint 87,0 % de rappel COVID au
test avec les masques du U-Net, contre 79,8 % pour son équivalent de l'expérience. Celui du 26 décembre
(`9c8d146`) atteignait 92,4 %. Les dix points de gain moyen sont donc sans doute surestimés.

## Intégration au pipeline (30 décembre 2026)

- `train_mask_unet` entraîne les deux U-Nets auxiliaires, `predict_masks` dessine les masques
  d'entraînement et de test, `preprocess` les utilise.
- `preprocess.train_masks: dataset` rétablit l'entraînement sur les masques du dataset. Le test
  garde dans tous les cas les masques du U-Net final, comme dans l'API.
- `evaluate` mesure donc maintenant le classifieur dans les conditions de l'API. Son accuracy
  n'est plus comparable à celle des runs précédents, testés avec les masques du dataset.
- `compare_train_masks.py` réutilise les masques du pipeline. La version qui a produit ces
  résultats est au commit `a25785a`.
