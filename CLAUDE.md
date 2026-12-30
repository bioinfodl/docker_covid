# CLAUDE.md — docker_covid (DS_COVID MLOps)

Industrialisation MLOps du pipeline DS_COVID : classification de radiographies pulmonaires
(COVID-19 · Lung Opacity · Normal · Viral Pneumonia). Repo GitHub **public** :
`Data-Team-DST/docker_covid`. Projet école (soutenance — voir § Calendrier).

---

## Contrat comportemental

**1 — Périmètre d'abord, action ensuite.**
Avant de commencer, énoncer les fichiers et services impactés. Si le périmètre touche plus d'un
service ou est ambigu → formuler ce qui va être touché et attendre confirmation.

**2 — Les frontières de service sont des lignes rouges.**
Zéro import Python direct entre `backend/`, `data-service/`, `log-service/`. Toute communication
inter-service passe par HTTP (`/health`, `/v1/...`, `/api/v1/...`). Si l'implémentation semble
demander une traversée de frontière autrement → STOP, proposer une alternative.

**3 — Zéro refactoring passant.**
Toucher uniquement ce qui est directement lié à la demande. Si un nettoyage est pertinent → le
signaler explicitement, jamais l'appliquer en silence.

**4 — "Done" = critères objectifs.**
Done = lint (`make lint`) propre + tests verts (`make test`) + coverage ≥ seuils (backend 80%,
data-service 80%) + aucune quality gate abaissée + `git status` propre.

**5 — Lire le code courant, jamais la mémoire.**
Avant toute affirmation sur un chemin, port, config ou fonction : lire le fichier. Ce CLAUDE.md
est un point de départ — le code en cours d'exécution est la seule source de vérité.

**6 — Tout ce qui est mis de côté doit être tracé et reproposé.**
Dès qu'une décision "je laisse ça de côté pour l'instant" est prise en cours de travail, la noter
explicitement et la reproposer à la fin de chaque réponse tant qu'elle n'est pas traitée ou
explicitement écartée par l'utilisateur.

**7 — Repo public : zéro fuite.** *(règle spécifique docker_covid)*
Avant tout commit ou push, grep les fichiers stagés pour toute référence interne, secret,
donnée personnelle ou identifiant réel (retour d'expérience : un résidu de projet précédent a
déjà fui dans des fichiers de règles avant d'être détecté ailleurs — même risque ici si un
fichier de config ou de notes est copié sans relecture). `.env` reste gitignoré en
permanence. `.claude/rules/`, `.claude/skills/`, `.claude/agents/` et `.claude/CLAUDE_AUDIT.md`
sont **volontairement publics** (transparence sur la configuration Claude Code de ce projet,
contenu relu avant chaque ajout) — le reste de `.claude/` (`settings.local.json`, `memory/`,
tout ce qui n'est pas explicitement exempté dans `.gitignore`) reste gitignoré en permanence.
Vérifier `git status` avant chaque push.

**8 — Toute réponse à l'utilisateur est en français.**

**9 — Valider en bac à sable, jamais en écrivant dans le repo réel.**
Toute vérification qui crée un venv, installe des dépendances ou exécute du code à titre de
test doit passer par une copie jetable (conteneur avec le repo monté en lecture seule + copie
dans l'espace du conteneur, ou tout sandbox équivalent), jamais en écrivant directement dans
les répertoires réels du repo. Retour d'expérience : une validation a partiellement écrasé un
`backend/.venv` réel préexistant en montant le repo en écriture directe dans un conteneur
Docker.

La copie doit lister explicitement les dossiers nécessaires (ex. `Makefile`, `pyproject.toml`,
`backend/`, `data-service/`, `ops/`…), jamais copier l'arbre complet avec des exclusions
(`tar --exclude=...`). Retour d'expérience : une copie par exclusion doit quand même parcourir
tout l'arbre pour décider quoi exclure — sur cette machine, les `.venv` locaux de chaque
service (backend/.venv, data-service/.venv, frontend/.venv, dashboard/.venv, chacun des
dizaines de milliers de petits fichiers) et `data/` (plusieurs Go) rendent ce parcours
extrêmement lent (plus de 10 minutes, bloqué). Une copie ciblée du même contenu utile a pris
quelques secondes.

**10 — Une erreur qui révèle un risque récurrent appelle une proposition de règle.**
Quand une erreur commise en session coûte du temps, risque une régression ou trompe
l'utilisateur (hypothèse fausse, vérification qui ne vérifie rien, effet de bord non anticipé)
— et que la cause n'est pas un simple faux pas ponctuel mais un risque qui peut se reproduire —
ne pas se contenter de corriger l'incident : proposer explicitement d'ajouter, modifier ou
supprimer une règle (CLAUDE.md ou `.claude/rules/`) pour empêcher la récidive. Proposition
seulement, jamais appliquée sans validation explicite de l'utilisateur — et pas systématique
pour chaque erreur mineure, sous peine de gonfler ce fichier de cas hyper-spécifiques.

---

## Validation humaine obligatoire

**`git push` : jamais exécuté par Claude, sans exception.** C'est systématiquement Steven qui
pousse. Un "go" ou "vas-y" sur le fond du travail ne vaut pas autorisation de push — préparer
le commit, le laisser prêt localement, et le dire explicitement plutôt que d'enchaîner sur un
push. *(Retour d'expérience 2026-08-31 : plusieurs push faits dans la foulée d'un commit sans
redemander, alors que la règle — en version "demander confirmation" — existait déjà plus bas.)*

Avant toute autre action irréversible, **stopper et demander une confirmation explicite** :

- `git pull`, `git merge`, `git reset`, `git rebase`
- Suppression de fichiers ou répertoires
- Opérations DVC destructives (`dvc gc`, force-push sur le remote MinIO)
- Modification de `.env`, credentials, clés API
- Déploiement (Kubernetes Phase 3, GHCR)
- Installation de paquets qui changent `requirements.txt`/`requirements-dev.txt` verrouillés

---

## Calendrier — à vérifier avant toute planification

D'après `dashboard/backlog.yaml` (à recroiser avec l'état réel, ne pas prendre pour argent comptant) :

| Phase | Contenu | Deadline | Statut déclaré |
|---|---|---|---|
| 1 | Env reproductible, API, CI/CD | 13/03/2026 | Livré |
| 2 | Microservices, MLflow, DVC, log-service | 20/03/2026 | Livré |
| 3 | CI/CD complet, Kubernetes | 24/04/2026 | Livré, sauf US-15 (latence) |
| 4 | Monitoring, Evidently, Drift | 01/09/2026 | Prometheus, Grafana, Evidently livrés ; reste US-21, US-22 |
| **Soutenance** | Présentation finale | **04/09/2026** | Non suivi dans le backlog, à confirmer avec l'utilisateur |

**US en attente** : US-15 (P95 < 500 ms), US-21 (ré-entraînement), US-22 (documentation finale).

⚠️ Si la date du jour est proche de la soutenance, **prioriser stabilité et sécurité sur
ambition** : pas de gros refactoring risqué à quelques jours de la démo. Confirmer l'urgence
réelle avec l'utilisateur avant toute action de nettoyage de grande ampleur.

---

## Architecture réelle

```
backend/                     FastAPI — port 8000 — inférence ML
├── Dockerfile                contexte de build = racine du repo, ne copie que backend/app
├── app/main.py               point d'entrée
├── app/config.py             configuration centralisée
├── app/api/                  health.py, predict.py, explain.py (Grad-CAM), security.py, metrics.py
├── app/models/loader.py      chargement du classifieur (MLflow Registry, sinon fichier local)
├── app/features/             preprocessing — copie locale de ds_covid.preprocessing, à garder
│                             identique à celle de l'entraînement ; le mask des poumons est demandé
│                             par HTTP au segmentation-service
└── app/schemas/              schémas Pydantic (réponses)

segmentation-service/        FastAPI — port 8001 — mask des poumons (U-Net final), /v1/segment
data-service/                FastAPI — port 5001 — stats et exploration des données
dvc-service/                 FastAPI — port 5003 — DVC status/pull/push/repro
log-service/                 FastAPI — port 5002 — agrégateur logs JSON centralisé
frontend/                    Streamlit — port 8501 — multi-pages (01_accueil … 07_conclusion)
dashboard/                   Flask — port 5050 — backlog agile + data explorer
demonstration/               Flask — port 5051 — façade démo produit ; appelle backend/ directement,
                             pas de dépendance à dashboard/
baseline/                    baseline sklearn — utilisée uniquement par backend/tests/

logging_config.py            une copie par service (backend, data, dvc, segmentation), pas de
                             dossier partagé

trainer/                     Pipeline d'entraînement — service dédié
├── Dockerfile                contexte trainer/, image de base infrastructure/docker/base
├── requirements.txt          extras trainer (mlflow, dvc[s3], jupyterlab, albumentations…)
├── src/ds_covid/             code commun aux stages, jamais importé par les autres services
├── scripts/                  un script par stage DVC + compare_*.py, drift_report.py
├── kaggle/                   notebook.ipynb + run.sh — entraînement sur Kaggle
└── tests/                    tests unitaires + test du pipeline de bout en bout

infrastructure/
├── docker/                   base, mlflow, monitoring (Prometheus, Grafana)
└── docker-compose.yml        stack complète ; profils `training` (trainer) et `monitoring`.
                              dashboard/ et demonstration/ n'y sont pas, lancés à part.

kubernetes/                  manifests K8s — racine, hors infrastructure/
ops/                         setup.sh, check_quality.sh, fix_style.sh, start_local.sh…
scripts/load_test/           Locust — test de charge sur /predict
data/raw.dvc                 42 330 fichiers (21 165 images + leurs masks), versionné DVC (806 MB)
dvc.yaml / params.yaml       Pipeline reproductible (dvc repro) : augment, preprocess_segmentation,
                             train_segmentation, evaluate_segmentation, train_mask_unet@1/@2,
                             predict_masks, preprocess, train, evaluate, compare_masks
```

**Isolation de service** : chaque service a son propre venv (`make setup-be`, `make setup-ds`…).
Ne jamais faire dépendre l'un de l'autre en Python direct.

---

## Stack & conventions

- **Python** 3.11+, PEP 8, type hints
- **API** : FastAPI (backend, segmentation, data, dvc, log) + Pydantic — Flask pour dashboard et
  demonstration (services simples, pas de couche service/router séparée à ce jour)
- **ML** : TensorFlow/Keras (classifieur CNN, U-Net à encodeur MobileNetV2), preprocessing image 256×256
- **Tests** : pytest — coverage ≥ 80% backend, ≥ 80% data-service (`make test`, `make test-be`,
  `make test-ds`)
- **Lint** : ruff + pylint (`make lint`, `make lint-full`, `make fix` pour auto-correction)
- **Data versioning** : DVC, remote MinIO (`make dvc-setup`, `make dvc-push`, `make dvc-pull`)
- **ML tracking** : MLflow (port 5000) + Postgres (backend MLflow) + MinIO (artifacts)
- **Containers** : Docker par service + `infrastructure/docker-compose.yml` (stack complète)
- **CI/CD** : `.github/workflows/cicd.yml` — lint → tests → SonarCloud → build GHCR → deploy (smoke test)
- **Secrets** : uniquement via `.env` (jamais commité — voir règle #7)

---

## Qualité — seuils à ne jamais abaisser

- Coverage : backend, data-service, dvc-service, segmentation-service ≥ 80% (`--cov-fail-under`)
- `ruff check` + `pylint` sans erreur bloquante (`make lint-full`)
- `verify=False` dans les appels HTTP : **interdit**
- `# noqa` / `# type: ignore` en masse : **interdit**
- Secrets/`.env`/`.claude/` (hors dossiers volontairement publics, règle #7) : jamais trackés par
  git (vérifier `.gitignore` avant tout ajout de fichier sensible)

---

## Skills utiles pour ce projet

Un sous-ensemble ciblé est fourni dans `.claude/skills/` :

| Quand | Skill |
|---|---|
| API FastAPI (backend, data-service) | `/fastapi-patterns` |
| Docker / docker-compose (stack multi-services) | `/docker-patterns` |
| Tests pytest, coverage | `/python-testing` |
| Code Python général | `/python-patterns` |
| Pipeline ML, DVC, MLflow, reproductibilité | `/mle-workflow` |
| Postgres (backend MLflow) | `/postgres-patterns` |
| Revue sécurité (repo public !) | `/security-review` |
| CI/CD, déploiement, rollback | `/deployment-patterns` |
| Migrations de schéma (si Postgres évolue) | `/database-migrations` |

---

## Modes opératoires

@.claude/CLAUDE_AUDIT.md
