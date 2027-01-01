# Premier run complet avec les masques des U-Nets à l'entraînement

**Statut : terminé le 31 décembre 2026. C'est la référence pour les prochaines comparaisons.**

Run Kaggle (2 GPU T4), commit `d00ad4e`, 6 h 39, les 10 étapes d'affilée, seed 42.

- **Entraînement du classifieur** : masques des deux U-Nets auxiliaires.
- **Test du classifieur** : masques du U-Net final, comme dans l'API.

## Scores du classifieur au test

4 235 radios, accuracy **91,0 %**, F1 macro **90,6 %**. Accuracy de validation : 90,8 %.

| Classe | Rappel | Précision | Radios de test |
|---|---|---|---|
| COVID | **88,7 %** | 87,0 % | 724 |
| Normal | 94,4 % | 92,0 % | 2 039 |
| Viral Pneumonia | 90,0 % | 96,0 % | 269 |
| Lung Opacity | 86,7 % | 90,5 % | 1 203 |

82 COVID sur 724 sont manqués : 45 classés Normal, 37 classés Lung Opacity.

## Le classifieur dépend-il encore des masques de test ?

Le même classifieur est testé avec les deux sortes de masques (`compare_masks`).

| Au test | Masques du dataset | Masques du U-Net final | p (McNemar) |
|---|---|---|---|
| Accuracy | 90,5 % | 91,0 % | 0,16 |
| Rappel COVID | 89,1 % | 88,7 % | 0,77 |
| Rappel Normal | 93,0 % | 94,4 % | 0,002 |
| Rappel Viral Pneumonia | 91,1 % | 90,0 % | 0,58 |
| Rappel Lung Opacity | 86,9 % | 86,7 % | 0,90 |

Le 26 décembre, un classifieur entraîné sur les masques du dataset perdait 5,7 points de rappel
COVID en passant aux masques du U-Net au test. Ici, l'écart est de 0,4 point, non significatif :
c'était le but du changement.

## U-Nets

| U-Net | Dice de validation | Dice au test, masque nettoyé |
|---|---|---|
| Final | 0,977 | 0,980 |
| Auxiliaire 1 | 0,975 | non mesuré |
| Auxiliaire 2 | 0,974 | non mesuré |

## Limites

- **Un seul entraînement.** Dans l'expérience du 27 décembre, la même méthode et la même seed
  donnaient 89,7 % d'accuracy et 88,8 % de rappel COVID au test. Un écart d'environ un point entre
  deux runs peut donc venir du hasard.
- **Doublons** : 88 radios de test ont une copie à l'entraînement, dont 87 COVID. Sans elles, le
  rappel COVID serait d'au moins 87,1 % (`2027-01-01-duplicates.md`).
- **Version du dataset.** Le dataset public de Kaggle a l'empreinte `050075f5…`, celle de
  `data/raw.dvc` en avril 2026. La version actuelle (`a918294d…`) compte 20 fichiers de plus, dont
  le contenu n'a pas été examiné. Le nombre de radios est le même : 21 165.
