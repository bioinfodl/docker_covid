# Vérification des User Stories — DS_COVID MLOps

Pour chaque US terminée : ce qui a été fait + comment vérifier sans ambiguïté.

> **Windows / PowerShell** : `curl` est un alias de `Invoke-WebRequest` en PowerShell.
> Utiliser soit `curl.exe` (disponible depuis Win10), soit lancer les commandes depuis WSL (`wsl bash`).
> Les exemples ci-dessous utilisent la syntaxe **bash / WSL**.

---

## S1 — Fondations & API d'inférence

### US-01 · Repo Git unifié + structure microservices ✅
**Fait :** Fusion DS_COVID + docker_covid, structure `backend/`, `frontend/`, `infrastructure/`, branches `main / dev / feature/*`.  
**Vérifier :**
```bash
git log --oneline --graph origin/main | head -10
ls -d backend frontend trainer infrastructure *-service
```

---

### US-02 · API FastAPI GET /health + POST /predict ✅
**Fait :** `/health` retourne `status + model_loaded`, `/predict` accepte une image multipart et retourne `predicted_class + confidence + scores`.  
**Vérifier :**
```bash
# WSL / Linux / macOS  (lancer depuis la racine du repo docker_covid)
make start-all             # MLflow doit tourner au premier démarrage
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/v1/predict \
     -F "file=@data/raw/COVID-19_Radiography_Dataset/COVID/images/COVID-1.png"
# → {"predicted_class":"COVID","confidence":0.97,"scores":{...}}
```
```powershell
# PowerShell (Windows)  (lancer depuis la racine du repo docker_covid)
curl.exe http://localhost:8000/health
curl.exe -X POST http://localhost:8000/api/v1/predict -F "file=@data/raw/COVID-19_Radiography_Dataset/COVID/images/COVID-1.png"
```

---

### US-03 · Docker Compose + images GHCR ✅
**Fait :** `infrastructure/docker-compose.yml` (stack complète). Images publiées sur GHCR via CI. Tags `sha-*`, branche, `latest` sur main.  
**Vérifier :**
```bash
make start-all
docker ps   # → backend, segmentation-service, data-service, dvc-service, log-service, streamlit, mlflow, postgres, minio UP
# Puis sur https://github.com/orgs/Data-Team-DST/packages : voir les 4 images taguées (backend, streamlit, data-service, segmentation-service)
```

---

### US-04 · Tests unitaires ≥ 40% coverage ✅
**Fait :** Objectif initial de 40 %, dépassé : la CI exige maintenant ≥ 80 % pour backend, data-service, dvc-service et segmentation-service. Le pipeline d'entraînement a aussi ses tests.  
**Vérifier :**
```bash
make test
# → tests verts pour tous les services, coverage ≥ 80 %
# Ou regarder le badge SonarCloud / artefact be-cov.xml dans GitHub Actions
```

---

### US-05 · DVC initialisé + remote MinIO ✅
**Fait :** `data/raw.dvc` tracke 42 330 fichiers (21 165 images et leurs masks, 806 MB). Remote MinIO `minio:9000` configuré. Push/pull fonctionnels depuis les containers.  
**Vérifier :**
```bash
make start-all
# Depuis le dashboard → onglet DVC → bouton "Pull" → doit retourner 200
dvc-service/.venv/bin/dvc status data/raw.dvc   # → "Data and pipelines are up to date" (venv : make setup-dvc)
```

---

## S2 — Microservices, MLflow & Versioning

### US-06 · MLflow Tracking Server containerisé ✅
**Fait :** Service `mlflow` dans `docker-compose.yml` (port 5000). Backend PostgreSQL, artifacts sur MinIO.  
**Vérifier :**
```bash
make start-all
open http://localhost:5000   # UI MLflow → onglet Experiments
```

---

### US-07 · Architecture microservices complète ✅
**Fait :** Un conteneur par service dans `infrastructure/docker-compose.yml` : `backend` :8000, `segmentation-service` :8001, `data-service` :5001, `log-service` :5002, `dvc-service` :5003. Ils communiquent uniquement par HTTP, sans code partagé.  
**Vérifier :**
```bash
make start-all
curl http://localhost:8001/health   # segmentation-service
curl http://localhost:5001/health   # data-service
curl http://localhost:5003/health   # dvc-service
curl http://localhost:5002/health   # log-service → {"status":"healthy","buffered_entries":N}
```

---

### US-08 · DVC pipeline reproductible ✅
**Fait :** `dvc.yaml` avec 10 étapes, de la séparation entraînement / test à l'évaluation du U-Net et du classifieur (détail dans le [README](../README.md#pipeline-dentraînement)). `params.yaml` pour tous les hyperparamètres. Métriques dans `outputs/`. Suivi MLflow pendant les entraînements.  
**Vérifier :**
```bash
make dvc-repro             # dans le conteneur trainer ; plusieurs heures, GPU nécessaire
cat outputs/metrics.json   # → {"val_accuracy":X,"val_loss":X,"epochs":N}

# Vérifier que les params sont pris en compte :
# changer train.epochs dans params.yaml, relancer → seules train et les étapes qui en
# dépendent (evaluate, compare_masks) se relancent
```

---

### US-09 · Qualité code ✅
**Fait :** `check_quality.sh` (ruff + pylint + tests + structure + code smell, cache ×17 speedup). `check_requirements.sh` (3 catégories TOOL/IMPLICIT/ACTIVE).  
**Vérifier :**
```bash
make lint-full
# → Rapport tmp/quality/report.txt, exit 0 si tout passe
bash ops/check_requirements.sh
```

---

### US-10 · Refactoring scripts ✅
**Fait :** Scripts dans `ops/`. `setup.sh` détecte OS (WSL/Linux/macOS). `start_services.sh` avec `-f infrastructure/docker-compose.yml`.  
**Vérifier :**
```bash
make setup-check     # → état de l'environnement local
make help            # → liste toutes les cibles disponibles
```

---

## S3 — CI/CD complet & API production-ready

### US-13 · Log-service centralisé + logs JSON ✅
**Fait :** `log-service/` (FastAPI :5002). Les services backend, data, dvc et segmentation ont chacun leur `logging_config.py` : stdout JSON + fichier rotatif `tmp/logs/{service}.log` + envoi async au log-service central des logs WARNING+ et, pour le backend, des scores de chaque prédiction. Non-bloquant (silencieux si log-service down).  
**Vérifier :**
```bash
make start-all
# Envoyer une image à /api/v1/predict (voir US-02) : ses scores partent au log-service.
# Les autres logs INFO restent locaux.

# Consulter les logs centralisés :
curl "http://localhost:5002/v1/logs?service=backend&limit=10"
# → {"total":N,"entries":[{"ts":"...","service":"backend","level":"INFO",...}]}

# Vérifier le fichier local :
cat tmp/logs/backend.log   # JSON une ligne par entrée
cat tmp/logs/all.log       # tous les services confondus
```

---

### US-14 · Docker Compose production-ready ✅
**Fait (Steven) :** `restart: unless-stopped` sur les services permanents, healthchecks sur la plupart, `deploy.resources.limits` sur tous, 0 secret hardcodé — toutes les variables dans `.env`. MLflow containerisé avec `start.sh` (db upgrade automatique au démarrage).  
**Vérifier :**
```bash
make start-all
docker inspect covid-xray-backend | grep -A5 RestartPolicy
# → "Name": "unless-stopped"
docker inspect covid-xray-backend | grep -A10 Healthcheck
# → Test, Interval, Retries définis
grep "POSTGRES_PASSWORD" infrastructure/docker-compose.yml
# → affiche uniquement "${POSTGRES_PASSWORD}" — jamais de valeur en dur
make verify   # → aucun ❌
```

---

## S3 (suite)

### US-11 · CI/CD pipeline complet ✅
**Fait :** lint → test → SonarCloud → build/push GHCR (matrix × 4 services) → job `deploy` (smoke-test) — tous verts dans `cicd.yml`. Le job `deploy` pull les images GHCR, `docker run` backend + data-service, `curl /health` sur les deux, puis cleanup. Mergé sur `main` via PR #20/#21.  
**Vérifier :**
```bash
# GitHub Actions → cicd.yml → job "Deploy smoke-test"
# → "GET /health → 200 ✅" dans les logs du runner
```

---

### US-12 · Sécurité API ✅
**Fait :** Clé API (`X-API-Key`) obligatoire sur `POST /api/v1/predict` (401 si absente/invalide en prod, libre si `API_KEY` vide en dev). `/health` et `/metrics` restent volontairement publics — nécessaires sans clé au healthcheck Docker (`infrastructure/docker-compose.yml`) et au smoke-test CI. Rate limiting 100 req/min par IP sur `/predict` (429 au-delà, via `slowapi`). Validation stricte de l'upload : content-type JPEG/PNG uniquement + taille max 10 Mo (`MAX_UPLOAD_SIZE_MB`), sinon 400.  
**Vérifier :**
```bash
make start-all

# /health et /metrics : toujours publics
curl http://localhost:8000/health   # → 200 sans clé

# /predict : clé API requise dès que API_KEY est configurée dans .env
curl -X POST http://localhost:8000/api/v1/predict -F "file=@image.png"
# → 401 si API_KEY est configurée côté serveur et absente ici
curl -X POST http://localhost:8000/api/v1/predict \
     -H "X-API-Key: <valeur de API_KEY>" -F "file=@image.png"
# → 200 (ou 503 si modèle non chargé)

# Rate limiting : au-delà de RATE_LIMIT_PER_MINUTE (100 par défaut) requêtes/min → 429
# Validation stricte : fichier non-image ou > MAX_UPLOAD_SIZE_MB → 400
```

---

### US-15 · Load test P95 < 500ms 🔄 mesuré, objectif non atteint
**Fait :** `scripts/load_test/locustfile.py` (Locust) — 10 req/s visées sur `POST /api/v1/predict` (10 users), image réelle du dataset, header `X-API-Key` si `API_KEY` est configurée. `make load-test` relève `RATE_LIMIT_PER_MINUTE` le temps du test (sinon il mesurerait les rejets 429), puis lance le test pendant 1 min. Rapport HTML + CSV dans `outputs/load_test/`.  
**Résultat du 2026-08-28, avec un modèle entraîné :** 56 requêtes, 0 échec, mais P95 = 17 s et P50 = 9,2 s. Cause probable, non confirmée : la segmentation et la classification s'enchaînent sur CPU.  
**Vérifier :**
```bash
make load-test   # nécessite un modèle ; sans lui, on mesure des réponses 503
# → outputs/load_test/report.html + report_stats.csv, colonne "95%"
```

---

### US-16 · Data augmentation ✅
**Fait :** Rotation, zoom et luminosité, plus un retournement horizontal pour les U-Nets, tirés à la volée pendant l'entraînement. Aucune variante n'est écrite sur disque (`augment.variants_per_image: 0`) : l'étape `augment` ne fait plus que séparer entraînement et test. La validation et le test ne sont jamais transformés.  
**Vérifier :**
```bash
grep -A8 "^augment:" params.yaml            # réglages
cat trainer/src/ds_covid/augmentation.py    # transformations
make test-trainer                           # tests, dont ceux de l'augmentation
```

---

## S4 — Monitoring, Drift & Maintenance

### US-18 · Prometheus + instrumentation FastAPI ✅
**Fait :** Instrumentation via `prometheus_client` directement (pas `prometheus-fastapi-instrumentator` —
son préfixe de métrique par défaut ne matchait pas `ds_covid_` déjà imposé par `alert_rules.yml`/le
dashboard Grafana provisionnés par `dev`). 8 métriques exposées sur `/metrics`
(`backend/app/api/metrics.py`) : `ds_covid_uptime_seconds`, `ds_covid_model_loaded`,
`ds_covid_predictions_total`, `ds_covid_http_requests_total{status,path}` (middleware générique
`app/middleware.py::track_http_metrics`, toutes routes), `ds_covid_inference_latency_seconds`
(histogram, secondes), `ds_covid_auth_failures_total` (`app/api/security.py`),
`ds_covid_low_confidence_predictions_total` (confidence < 0.6) et
`ds_covid_predictions_by_class_total{predicted_class}` (`app/api/predict.py`). Lockfile
`backend/requirements-dev.txt` régénéré avec `prometheus-client==0.20.0` (pip-compile en
conteneur Linux, jamais sur la machine Windows locale).  
**Vérifier :**
```bash
make monitoring-start   # backend + prometheus + grafana
curl http://localhost:8000/metrics | grep ds_covid_   # → 8 métriques, # HELP/# TYPE présents

open http://localhost:9090/targets   # → target "backend" UP
open http://localhost:9090/alerts    # → 7 règles, aucune en erreur de parsing PromQL
open http://localhost:3000           # → dashboard "COVID X-Ray Backend", panels avec données
```

---

### US-19 · Grafana dashboard ≥ 5 panels + alertes ✅
**Fait :** Dashboard « COVID X-Ray Backend » (10 panels) provisionné automatiquement : latence P50/P95, taux d'erreurs 5xx, débit, distribution des classes, prédictions à faible confiance… Alertes Prometheus, dont P95 > 1 s et taux d'erreurs > 5 %.  
**Vérifier :**
```bash
make monitoring-start
open http://localhost:3000          # → dashboard "COVID X-Ray Backend"
open http://localhost:9090/alerts   # → règles d'alerte
```

---

### US-20 · Evidently — détection dérive données ✅
**Fait :** `trainer/scripts/drift_report.py` compare les scores de prédiction reçus par le log-service à ceux d'un échantillon de 500 images d'entraînement (PSI, seuil 0,2, et Jensen-Shannon par classe). La dérive est donc mesurée sur les **sorties** du modèle, pas sur les pixels des radios. Rapport versionné par DVC et affiché sur `demonstration` (:5051/monitoring).  
**Vérifier** (il faut un classifieur, `data/processed/X_train.npy` et des prédictions récentes dans le log-service) :
```bash
# Dans l'environnement du trainer (conteneur ou venv), depuis la racine du repo
python trainer/scripts/drift_report.py
open outputs/drift/report.html
```

---

### US-21 · Pipeline re-entraînement semi-automatique 🔄 à faire
**Objectif :** `trigger_retrain.sh` : détecte dérive (PSI > 0.2) → lance training DVC → log MLflow → promeut si accuracy ≥ 85% (confirmation manuelle).  
**Vérifier (une fois fait) :**
```bash
bash scripts/trigger_retrain.sh --dry-run   # → affiche ce qui serait fait
```

---

### US-22 · Documentation finale — README + ADRs + runbooks 🔄 à faire
**Objectif :** README : clone → services up en 3 commandes. ADRs dans `docs/adr/`. Runbooks dans `docs/runbooks/` (restart, rollback modèle, re-entraînement).  
**Vérifier (une fois fait) :**
```bash
# Peer review : clone depuis zéro, suivre le README
git clone https://github.com/Data-Team-DST/docker_covid.git && cd docker_covid
make setup && make start-all   # → tous les services up sans intervention manuelle
ls docs/adr/ docs/runbooks/
```

---

> **Récap en direct** : `make verify` (ou `./verify.sh`) génère le vrai récapitulatif ✅/❌
> basé sur l'état actuel des services. Ce fichier documente le *quoi* et le *comment* ;
> `verify.sh` vérifie le *est-ce que ça marche*.
