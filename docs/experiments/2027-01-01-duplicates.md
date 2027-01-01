# Y a-t-il les mêmes radios à l'entraînement et au test ?

**Statut : mesuré le 1er janvier 2027. Oui, surtout pour le COVID. Correction à décider.**

## Question

Le dataset rassemble plusieurs collections : une même radio peut y figurer sous deux noms. La
séparation entraînement / test se fait par fichier, donc une copie peut se trouver de chaque côté.
Le classifieur serait alors testé sur une radio qu'il a déjà apprise.

## Méthode

- Script `trainer/scripts/find_duplicates.py`, sur les 21 165 radios, avec la séparation du pipeline.
- Copies exactes : mêmes pixels.
- Copies proches : score de ressemblance des détails fins (côtes, vaisseaux), insensible à la
  luminosité, au contraste et à un décalage de quelques pixels.
- Huit paires par tranche de score, tirées au hasard, regardées à l'œil :

| Score | Ce qu'on voit |
|---|---|
| 0,9 et plus | La même radio, parfois avec un autre cadrage ou contraste |
| 0,8 à 0,9 | Mélange : copies annotées, radios très semblables, quelques personnes différentes |
| Moins de 0,8 | Surtout des personnes différentes |

On retient donc **0,9**.

## Résultats

| | Pixels identiques | Score ≥ 0,9 |
|---|---|---|
| Paires de copies, tout le dataset | 91 | 362 |
| Radios de test ayant une copie à l'entraînement | 18 | **88 sur 4 235** |
| dont COVID | 17 | **87 sur 724 (12 %)** |
| dont Viral Pneumonia | 1 | 1 sur 269 |
| Copies de classes différentes | 0 | 0 |

## Effet sur les scores

Au pire, le classifieur a reconnu les 88 copies uniquement parce qu'il les avait apprises. En les
retirant du test, les scores du run du 31 décembre (masques du U-Net final au test) deviennent :

| Au test | Mesuré | Sans les copies, au pire |
|---|---|---|
| Rappel COVID | 88,7 % | 87,1 % |
| Accuracy | 91,0 % | 90,8 % |

Les conclusions des expériences précédentes ne sont pas remises en cause : elles comparent des
méthodes testées sur les mêmes radios. Leurs scores sont seulement un peu optimistes.

## Limites

- Les copies retournées, tournées ou très recadrées ne sont pas détectées.
- Deux radios différentes d'un même patient non plus, et le dataset ne permet pas de les relier.
- La séparation entraînement / validation a le même défaut. Il n'a pas été chiffré.
