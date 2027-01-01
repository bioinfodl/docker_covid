# DS_COVID — Projet MLOps

Classification automatique de radiographies pulmonaires
(COVID-19 · Lung Opacity · Normal · Viral Pneumonia)

> **Projet MLOps** — Industrialisation du pipeline DS_COVID
> Phases 1→4 | Mars → Septembre 2026

---

## Premier démarrage (une seule fois)

```bash
# 1. Cloner le repo
git clone https://github.com/Data-Team-DST/docker_covid.git
cd docker_covid

# 2. Setup (venv, deps, .env, dossiers)
make setup

# 3. Récupérer les données et les modèles (DAGSHUB_USERNAME et DAGSHUB_TOKEN dans .env)
make dvc-pull-dagshub

# 4. Démarrer toute la stack
make start-all
```

> **Premier démarrage : toujours `make start-all`.** Les commandes qui ne lancent que le backend
> (`make start`, `make monitoring-start`, `make presentation-all`) peuvent échouer si MLflow ne
> tourne pas encore.
>
> `make dvc-pull-dagshub` se termine par une erreur `Checkout failed` si une étape du pipeline n'a
> encore jamais été enregistrée dans `dvc.lock`. Les autres fichiers sont quand même récupérés.

> **Pré-requis** : [Docker Desktop](https://www.docker.com/products/docker-desktop/) installé et démarré.
>
> **WSL2** : activer la distro dans Docker Desktop → Settings → Resources → WSL Integration.
> Sans ça, `docker` ne sera pas trouvé dans le terminal WSL.

### Commandes de dev (sans `make`)

```bash
# Depuis la racine du projet (WSL ou Git Bash)
bash ops/setup.sh          # setup
bash ops/check_quality.sh  # qualité
bash ops/fix_style.sh      # auto-style
bash ops/start_local.sh    # backend+frontend sans Docker
```

> ⚠️ Toujours utiliser des `/` (slash) et non des `\` (backslash) en WSL/bash.

---

## Commandes du quotidien

`make help` affiche la liste complète.

```bash
make start-all        # stack complète
make start            # backend et segmentation-service seuls
make stop             # arrêter tous les services
make logs             # logs backend en temps réel
make build            # reconstruire les images
make test             # tests de tous les services et du pipeline d'entraînement
make lint             # vérification qualité
make fix              # auto-correction du style (black + isort + ruff)
make dashboard        # backlog agile et explorateur de données
make demonstration    # démo produit (nécessite le backend)
make monitoring-start # Prometheus + Grafana
make load-test        # test de charge sur /api/v1/predict (nécessite un modèle)
make verify           # démarre la stack et vérifie les US
```

| Service | URL | Rôle | Démarré par |
|---|---|---|---|
| Backend | http://localhost:8000 | API de prédiction, Swagger sur `/docs` | `make start-all` |
| Segmentation | http://localhost:8001 | Dessine le mask des poumons des images envoyées à l'API | `make start-all` |
| Data Service | http://localhost:5001 | Statistiques et exploration des données | `make start-all` |
| DVC Service | http://localhost:5003 | DVC : status, pull, push, repro | `make start-all` |
| Log Service | http://localhost:5002 | Logs JSON centralisés | `make start-all` |
| Streamlit | http://localhost:8501 | Frontend multi-pages | `make start-all` |
| MLflow | http://localhost:5000 | Suivi des entraînements, registre de modèles | `make start-all` |
| MinIO | http://localhost:9001 | Stockage DVC et artefacts MLflow | `make start-all` |
| Prometheus | http://localhost:9090 | Métriques et alertes | `make monitoring-start` |
| Grafana | http://localhost:3000 | Tableaux de bord | `make monitoring-start` |
| Dashboard | http://localhost:5050 | Backlog agile, explorateur de données | `make dashboard` |
| Démonstration | http://localhost:5051 | Démo produit : contexte, prédicteur, modèles | `make demonstration` |

---

## Structure du projet

```
docker_covid/
├── backend/                 # API FastAPI de prédiction (/health, /metrics, /api/v1/predict, /api/v1/explain)
├── segmentation-service/    # API FastAPI : mask des poumons par le U-Net final
├── data-service/            # API FastAPI : statistiques et exploration des données
├── dvc-service/             # API FastAPI : commandes DVC
├── log-service/             # API FastAPI : logs JSON centralisés
├── frontend/                # Streamlit multi-pages (01_accueil … 07_conclusion)
├── dashboard/               # Flask : backlog agile et explorateur de données
├── demonstration/           # Flask : démo produit, appelle le backend
├── trainer/                 # Entraînement
│   ├── src/ds_covid/        # Package commun aux étapes du pipeline
│   ├── scripts/             # Un script par étape, plus les comparaisons et le rapport de dérive
│   ├── kaggle/              # Notebook et lanceur pour entraîner sur Kaggle
│   └── tests/               # Tests unitaires et tests du pipeline de bout en bout
├── baseline/                # Modèle sklearn de référence
├── scripts/load_test/       # Locust : charge sur POST /api/v1/predict
├── infrastructure/
│   ├── docker-compose.yml   # Stack complète
│   └── docker/              # Image de base, MLflow, Prometheus et Grafana
├── kubernetes/              # Manifests K8s
├── ops/                     # setup, qualité, style, démarrage local
├── docs/                    # Doc du pipeline, expériences, architecture, vérification des US
├── data/
│   ├── raw.dvc              # Dataset versionné par DVC (42 330 fichiers : images et masks)
│   └── models/              # Modèles .keras (non versionnés par Git)
├── outputs/                 # Métriques et rapports du pipeline
├── dvc.yaml                 # Étapes du pipeline
├── params.yaml              # Hyperparamètres versionnés
├── Makefile                 # Toutes les commandes
└── .github/workflows/       # Lint, tests, build et déploiement des images
```

---

## Configuration

`make setup` copie `.env.example` vers `.env`, à adapter si besoin. `.env` n'est jamais commité.

| Variable | Rôle |
|---|---|
| `MODEL_PATH` | Classifieur utilisé si aucun modèle n'est disponible dans le registre MLflow |
| `API_KEY` | Clé attendue dans l'en-tête `X-API-Key` ; vide = API ouverte, pour le développement seulement |
| `RATE_LIMIT_PER_MINUTE`, `MAX_UPLOAD_SIZE_MB` | Limites de l'API |
| `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN` | Accès à DagsHub (données DVC et suivi MLflow) |
| `DAGSHUB_MLFLOW_TRACKING_URI` | Avec les deux précédentes, copie chaque entraînement sur DagsHub ; sinon, suivi local seul |

**Sans classifieur**, l'API démarre quand même : `/health` répond `model_loaded: false` et
`/api/v1/predict` renvoie 503. Elle renvoie aussi 503 si le service de segmentation est indisponible.

---

## Pipeline d'entraînement

> Documentation illustrée : [`docs/pipeline.html`](docs/pipeline.html), à ouvrir dans un navigateur.

Le classifieur ne voit que les poumons : le reste de la radio est effacé grâce à un **mask**. Le
dataset fournit des masks, mais une radio envoyée à l'API n'en a pas : c'est un U-Net qui le dessine.
Le pipeline entraîne donc le U-Net et le classifieur, en 10 étapes définies dans [`dvc.yaml`](dvc.yaml).

| # | Étape | Ce qu'elle fait |
|---|---|---|
| 1 | `augment` | Sépare les 21 165 radios en entraînement (80 %) et test (20 %), puis retire de l'entraînement les copies d'une même radio |
| 2 | `preprocess_segmentation` | Prépare les paires radio / mask du dataset pour les U-Nets |
| 3 | `train_segmentation` | Entraîne le U-Net final, celui de l'API, sur toutes les radios d'entraînement |
| 4 | `evaluate_segmentation` | Mesure le U-Net final sur les radios de test |
| 5 | `train_mask_unet@1` et `@2` | Entraînent deux U-Nets auxiliaires, chacun sur une moitié des radios d'entraînement |
| 6 | `predict_masks` | Dessine les masks de l'entraînement et ceux du test |
| 7 | `preprocess` | Applique les masks, recadre sur les poumons, renforce le contraste |
| 8 | `train` | Entraîne le classifieur |
| 9 | `evaluate` | Mesure le classifieur sur les radios de test |
| 10 | `compare_masks` | Teste ce même classifieur avec les masks du dataset, pour comparaison |

### Quels masks pour le classifieur ?

| | Masks utilisés | Pourquoi |
|---|---|---|
| **Entraînement** | Ceux des 2 U-Nets auxiliaires, chacun dessinant les radios qu'il n'a **pas** apprises | Le classifieur apprend sur des masks aussi imparfaits que ceux de l'API |
| **Test** | Ceux du U-Net final | Mêmes conditions que dans l'API |

`preprocess.train_masks: dataset` revient aux masks du dataset pour l'entraînement ; le test ne
change pas. Mesures : [comparaison des masks d'entraînement](docs/experiments/2026-12-27-classifier-training-masks.md).

### Augmentation

Les transformations (rotation, zoom, luminosité, et retournement horizontal pour les U-Nets) sont
tirées au hasard **pendant l'entraînement** : aucune variante n'est stockée, et le modèle ne revoit pas
deux fois la même variante. Les images de validation et de test ne sont jamais transformées.

### Lancer le pipeline en local

```bash
make dvc-pull-dagshub   # récupère data/raw
make dvc-repro          # lance le pipeline dans le conteneur trainer (GPU)
```

Seules les étapes dont le code, les données ou les paramètres ont changé sont rejouées. Un
entraînement interrompu reprend là où il s'était arrêté.

### Lancer le pipeline sur Kaggle

1. Importer [`trainer/kaggle/notebook.ipynb`](trainer/kaggle/notebook.ipynb) dans Kaggle.
2. Y ajouter le dataset public *COVID-19 Radiography Database*, choisir l'accélérateur **GPU T4 x2**
   et activer Internet.
3. Pour copier le suivi MLflow sur DagsHub, enregistrer les accès dans les **Secrets Kaggle**, jamais
   dans le code.
4. Lancer avec **Save Version** : l'exécution continue sans navigateur ouvert.

Le pipeline s'arrête proprement avant la limite de 12 h d'une session. Pour le continuer, joindre la
sortie de cette session en entrée du notebook et le relancer. Les modèles et rapports sont dans le
dossier `results/` de la sortie.

### Paramètres principaux ([`params.yaml`](params.yaml))

| Paramètre | Valeur | Rôle |
|---|---|---|
| `preprocess.test_split` | 0.2 | Part des radios réservée au test |
| `preprocess.duplicate_min_score` | 0.9 | Ressemblance à partir de laquelle deux radios sont des copies |
| `preprocess.train_masks` | `unet` | Masks d'**entraînement** du classifieur : `unet` ou `dataset` |
| `train.epochs` | 30 | Maximum ; arrêt après 10 epochs sans progrès |
| `train.views_per_epoch` | 4 | Passages de chaque radio par epoch, chacun transformé différemment |
| `train.val_split` | 0.15 | Part de l'entraînement réservée à la validation |
| `segmentation.freeze_epochs` | 8 | U-Net, phase 1 : seul le décodeur apprend |
| `segmentation.fine_tune_epochs` | 25 | U-Net, phase 2 : tout le réseau apprend |
| `segmentation.min_val_dice` | 0.9 | En dessous, le U-Net n'entre pas dans le registre MLflow |

### Résultats

| Fichier de `outputs/` | Contenu |
|---|---|
| `metrics.json` | Classifieur : scores de validation |
| `evaluation_report.json` | Classifieur : accuracy, matrice de confusion et scores par classe au test |
| `mask_comparison.json` | Même classifieur testé avec les masks du U-Net final, puis ceux du dataset |
| `segmentation_metrics.json` | U-Net final : scores de validation |
| `segmentation_evaluation_report.json` | U-Net final : scores au test |
| `mask_unet_1_metrics.json`, `mask_unet_2_metrics.json` | U-Nets auxiliaires : scores de validation |
| `augment_stats.json`, `preprocess_stats.json`, `preprocess_segmentation_stats.json` | Nombre d'images par étape |
| `removed_copies.txt` | Radios retirées de l'entraînement car présentes ailleurs |

```bash
dvc metrics show   # affiche les métriques
dvc params diff    # compare les paramètres au dernier commit
```

Les essais qui ont motivé ces réglages sont décrits dans [`docs/experiments/`](docs/experiments/),
un fichier daté par expérience.

`train.architecture` choisit le classifieur : `cnn`, celui du pipeline, ou `inception_v3`, pré-entraîné
sur ImageNet. Ce dernier est à l'essai :
[comparaison prête, pas encore lancée](docs/experiments/2027-01-01-pretrained-classifier.md).

---

## Tests

```bash
make test               # tout
make test-be            # backend
make test-ds            # data-service
make test-dvc           # dvc-service
make test-segmentation  # segmentation-service
make test-trainer       # pipeline d'entraînement (CPU)
```

Chaque commande crée ou met à jour le venv du service concerné. Coverage minimale : 80 % pour les
quatre services.

> **Windows** : si les tests échouent avec `venv Windows détecté`, relancer la commande depuis WSL
> (le venv doit être créé par bash, pas par VSCode).

---

## API — Endpoints

### `GET /health`
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_source": "registry",
  "segmentation_service_available": true,
  "segmentation_service_model_source": "local",
  "model_version": "1.0.0",
  "api_version": "1.0.0",
  "classes": ["COVID", "Normal", "Viral_Pneumonia", "Lung_Opacity"]
}
```

### `POST /api/v1/predict`
- **Input** : image JPEG/PNG, 10 Mo maximum (`multipart/form-data`, champ `file`)
- **En-tête** : `X-API-Key` si `API_KEY` est défini
- **Output** :
```json
{
  "predicted_class": "COVID",
  "confidence": 0.92,
  "scores": {"COVID": 0.92, "Lung_Opacity": 0.04, "Normal": 0.03, "Viral_Pneumonia": 0.01},
  "latency_ms": 245.3
}
```

### `POST /api/v1/explain`
Même entrée. Renvoie une image PNG (Grad-CAM) montrant les zones qui ont pesé dans la prédiction.

### `GET /metrics`
Métriques au format Prometheus.

Documentation interactive : http://localhost:8000/docs

---

## Roadmap MLOps

| Phase | Contenu | Statut |
|---|---|---|
| **1** | Environnement reproductible, API, CI/CD | ✅ Livré |
| **2** | Microservices, MLflow, DVC, log-service | ✅ Livré |
| **3** | CI/CD complet, sécurité, Kubernetes | Livré, sauf l'objectif de latence (US-15) |
| **4** | Monitoring, dérive, maintenance | Prometheus, Grafana et Evidently livrés |

**Restent à faire** : US-15 (95 % des prédictions en moins de 500 ms, non atteint), US-21
(ré-entraînement semi-automatique) et US-22 (documentation finale). Le détail de chaque US est dans
[`dashboard/backlog.yaml`](dashboard/backlog.yaml).

---

## Contexte

Ce projet part du travail Data Science réalisé en année précédente (repo [`DS_COVID`](https://github.com/Data-Team-DST/DS_COVID)) :
modélisation CNN + InceptionV3, preprocessing, SHAP/LIME, Streamlit multi-pages.
L'objectif MLOps est d'industrialiser ce pipeline : versioning, API, CI/CD, monitoring.
