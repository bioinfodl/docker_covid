#!/bin/bash
# Runs the DVC pipeline in a Kaggle session. Called by notebook.ipynb.
#
# The repository lives on the session scratch disk; only what is worth keeping is copied
# to /kaggle/working, the folder Kaggle saves. To continue an interrupted training, attach
# the output of the previous session as an input of the notebook and run it again.
set -euo pipefail

INPUT_DIR=${INPUT_DIR:-/kaggle/input}
WORK_DIR=${WORK_DIR:-/kaggle/working}
VENV_DIR=${VENV_DIR:-/kaggle/tmp/venv}
LOCAL_DATASET=${LOCAL_DATASET:-/kaggle/tmp/raw}
RESULTS="$WORK_DIR/results"
SESSION_HOURS=${SESSION_HOURS:-12}
# Left for saving the models, the evaluation and the copy once the training has stopped
MARGIN_MINUTES=${MARGIN_MINUTES:-45}

cd "$(dirname "$0")/../.."

require_gpu_session() {  # before the long installation
    [ "${ALLOW_CPU:-0}" = 1 ] && return
    nvidia-smi -L 2>/dev/null || compgen -G "/dev/nvidia[0-9]*" \
        || { echo "[ERREUR] Cette session n'a pas de GPU : choisir l'accélérateur, puis redémarrer la session (ALLOW_CPU=1 pour forcer)"; exit 1; }
}

isolate_environment() {
    # Kaggle puts its own CUDA in LD_LIBRARY_PATH, which wins over the paths built in
    # TensorFlow: put the CUDA libraries of this environment first, and keep the rest for the
    # driver (libcuda).
    local libs
    libs=$(find "$VENV_DIR"/lib/python3.11/site-packages/nvidia -maxdepth 2 -name lib -type d | paste -sd:)
    export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset PYTHONPATH  # packages of the Kaggle image, for another Python version
    export MPLBACKEND=agg  # Jupyter sets its own backend, absent here: importing Keras fails
}

check_gpu() {
    [ "${ALLOW_CPU:-0}" = 1 ] && return
    local log="$VENV_DIR/check_gpu.log"
    if python -c 'import sys, tensorflow as tf; sys.exit(not tf.config.list_physical_devices("GPU"))' >"$log" 2>&1; then
        return
    fi
    echo "[ERREUR] La session a un GPU, mais TensorFlow ne peut pas l'utiliser. Son message :"
    cat "$log"
    echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
    nvidia-smi || true
    exit 1
}

find_input() {  # find_input <type> <name>: the mount depth depends on the Kaggle input
    find -L "$INPUT_DIR" -maxdepth 6 -type "$1" -name "$2" -print -quit
}

setup_environment() {
    [ -x "$VENV_DIR/bin/dvc" ] && return
    pip install -q --only-binary=":all:" uv==0.9.18
    uv venv -q --python 3.11 "$VENV_DIR"
    uv pip install -q --python "$VENV_DIR/bin/python" --require-hashes -r trainer/requirements-kaggle.txt
}

copy_dataset() {  # copy_dataset <folder>: to $LOCAL_DATASET
    # Inputs take about 70 ms to open each file, and DVC reads files under 1 MiB one at a time:
    # hashing the dataset took 48 minutes. Reading many files at once hides this delay.
    local start=$SECONDS partial="$LOCAL_DATASET.partial" expected copied
    [ -d "$LOCAL_DATASET" ] && return
    rm -rf "$partial"
    mkdir -p "$partial"
    (cd "$1" && find -L . -type d -print0) | (cd "$partial" && xargs -0 mkdir -p) || return 1
    (cd "$1" && find -L . -type f -print0 | xargs -0 -P 64 -n 32 cp --parents -t "$partial") || return 1
    expected=$(find -L "$1" -type f | wc -l)
    copied=$(find "$partial" -type f | wc -l)
    [ "$expected" -eq "$copied" ] || return 1
    mv "$partial" "$LOCAL_DATASET"
    echo "[INFO] $copied fichiers copiés sur le disque local en $((SECONDS - start)) s"
}

link_dataset() {
    local dataset class sub
    dataset=$(find_input d COVID-19_Radiography_Dataset)
    [ -n "$dataset" ] || { echo "[ERREUR] COVID-19_Radiography_Dataset absent de $INPUT_DIR"; exit 1; }
    for class in COVID Normal "Viral Pneumonia" Lung_Opacity; do
        for sub in images masks; do
            [ -d "$dataset/$class/$sub" ] || { echo "[ERREUR] Dossier absent : $class/$sub"; exit 1; }
        done
    done
    # With raw.dvc present, dvc repro would silently rewrite it if the content differs, and
    # copy the dataset to its cache. Without it, data/raw is a plain dependency.
    if [ -f data/raw.dvc ]; then mv data/raw.dvc "$VENV_DIR/raw.dvc.expected"; fi
    dataset=$(dirname "$dataset")
    if copy_dataset "$dataset"; then
        dataset=$LOCAL_DATASET
    else
        echo "[WARN] Copie locale du dataset impossible : lecture directe, bien plus lente"
    fi
    ln -sfn "$dataset" data/raw
}

restore_previous_session() {
    local state previous model md5
    state=$(find_input f session.lock)
    if [ -z "$state" ]; then
        echo "[INFO] Aucune session précédente : départ de zéro"
        rm -f dvc.lock  # describes outputs that are not on this machine
        return
    fi
    previous=$(dirname "$state")
    echo "[INFO] Reprise des résultats de $previous"
    cp "$previous/session.lock" dvc.lock
    mkdir -p data/models data/checkpoints outputs
    cp -r "$previous/models/." data/models/
    # DVC runs a stage again when its output is missing from the cache, even if nothing
    # changed: put the models back there, under the md5 of their content.
    for model in data/models/*.keras; do
        [ -f "$model" ] || continue
        md5=$(md5sum "$model" | cut -d' ' -f1)
        mkdir -p ".dvc/cache/files/md5/${md5:0:2}"
        cp "$model" ".dvc/cache/files/md5/${md5:0:2}/${md5:2}"
    done
    cp -r "$previous/checkpoints/." data/checkpoints/
    cp -r "$previous/outputs/." outputs/
    if [ -f "$previous/mlflow.db" ]; then cp "$previous/mlflow.db" "$WORK_DIR/mlflow.db"; fi
    chmod -R u+w data/models data/checkpoints outputs dvc.lock "$WORK_DIR"  # inputs are read-only
}

save_results() {
    mkdir -p "$RESULTS"/{models,checkpoints,outputs} data/checkpoints
    if [ -f dvc.lock ]; then cp dvc.lock "$RESULTS/session.lock"; fi
    cp -r data/models/. "$RESULTS/models/"
    cp -r data/checkpoints/. "$RESULTS/checkpoints/"
    cp -r outputs/. "$RESULTS/outputs/"
    if [ -f "$WORK_DIR/mlflow.db" ]; then cp "$WORK_DIR/mlflow.db" "$RESULTS/mlflow.db"; fi
    echo "[INFO] Résultats copiés dans $RESULTS"
}

compare_dataset() {
    local expected actual
    expected=$(grep -oE '[a-f0-9]{32}\.dir' "$VENV_DIR/raw.dvc.expected" || true)
    actual=$(grep -sA2 'path: data/raw$' dvc.lock | grep -oE '[a-f0-9]{32}\.dir' | head -1 || true)
    if [ -z "$actual" ]; then
        echo "[WARN] Dataset non comparé à data/raw.dvc : le stage augment n'a pas abouti"
    elif [ "$expected" = "$actual" ]; then
        echo "[INFO] Dataset identique à celui versionné par DVC"
    else
        echo "[WARN] Dataset différent de data/raw.dvc : attendu $expected, utilisé $actual"
    fi
}

START=$(date +%s)
require_gpu_session
setup_environment
export PATH="$VENV_DIR/bin:$PATH"
export DVC_NO_ANALYTICS=1
export MLFLOW_TRACKING_URI="sqlite:///$WORK_DIR/mlflow.db"
export MLFLOW_HTTP_REQUEST_MAX_RETRIES=3
export DS_COVID_DEADLINE=$((START + SESSION_HOURS * 3600 - MARGIN_MINUTES * 60))

isolate_environment
check_gpu
link_dataset
restore_previous_session
trap save_results EXIT
dvc config --local cache.type hardlink,symlink  # no second copy of the arrays

status=0
dvc repro || status=$?
compare_dataset
if [ "$status" -ne 0 ]; then
    echo "[WARN] Pipeline incomplet (code $status). Si l'entraînement a été arrêté par la limite"
    echo "       de temps, joindre la sortie de ce notebook en entrée et relancer."
fi
if [ "$status" -eq 0 ] && [ "${COMPARE_FLIP:-0}" = 1 ]; then
    python trainer/scripts/compare_flip.py || status=$?
fi
if [ "$status" -eq 0 ] && [ "${COMPARE_TRAIN_MASKS:-0}" = 1 ]; then
    python trainer/scripts/compare_train_masks.py || status=$?
fi
if [ "$status" -eq 0 ] && [ "${COMPARE_PRETRAINED:-0}" = 1 ]; then
    python trainer/scripts/compare_pretrained.py || status=$?
fi
exit "$status"
