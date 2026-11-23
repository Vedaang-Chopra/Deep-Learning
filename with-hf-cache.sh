#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$repo_root/model_training/.hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"

if [ "$#" -eq 0 ]; then
    project_jupyter="$repo_root/../learning_env/bin/jupyter"
    if [ -x "$project_jupyter" ]; then
        exec "$project_jupyter" lab
    fi
    exec jupyter lab
fi

exec "$@"
