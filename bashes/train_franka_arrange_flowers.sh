#!/usr/bin/env bash
# Pi0.5: official norm computation followed by training on flower_v9_c.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

CONFIG_NAME="pi05_franka_arrange_flowers"
REPO_ID="flower_v9_c"
EXP_NAME="${EXP_NAME:-franka_arrange_flowers}"

[[ -f "$HF_LEROBOT_HOME/$REPO_ID/meta/info.json" ]] || {
    echo "Dataset metadata is missing or unreadable: $HF_LEROBOT_HOME/$REPO_ID/meta/info.json" >&2
    exit 1
}

echo "Computing norm: $CONFIG_NAME ($HF_LEROBOT_HOME/$REPO_ID)"
prepare_norm "$CONFIG_NAME"

echo "Training: $CONFIG_NAME / $EXP_NAME"
exec "$PYTHON" -m scripts.train "$CONFIG_NAME" --exp-name "$EXP_NAME" "${NORM_ASSET_ARGS[@]}" "$@"
