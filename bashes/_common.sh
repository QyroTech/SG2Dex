#!/usr/bin/env bash
# Shared environment for the two dataset launchers; source this file.
set -euo pipefail

SG2DEX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SG2DEX_ROOT"

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$SG2DEX_ROOT/.venv/bin/python" ]]; then
        PYTHON="$SG2DEX_ROOT/.venv/bin/python"
    elif [[ -x "$SG2DEX_ROOT/../dexpi/.venv/bin/python" ]]; then
        PYTHON="$SG2DEX_ROOT/../dexpi/.venv/bin/python"
    else
        echo "No Python environment found. Run GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen in $SG2DEX_ROOT, or set PYTHON." >&2
        exit 1
    fi
fi
command -v "$PYTHON" >/dev/null || { echo "Python executable not found: $PYTHON" >&2; exit 1; }

# Reusing dexpi's dependencies is safe only when both editable packages resolve
# to this checkout. The repository root also makes scripts.* importable.
export PYTHONPATH="$SG2DEX_ROOT/src:$SG2DEX_ROOT/packages/openpi-client/src:$SG2DEX_ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Python: $PYTHON"
echo "Source: $SG2DEX_ROOT"

# These asset overrides apply to both computation and training. Without an
# explicit asset ID the config derives one from the dataset and norm layout.
NORM_ASSET_ARGS=(--data.assets.assets-dir "${NORM_ASSETS_DIR:-$SG2DEX_ROOT/assets/norms}")
if [[ -n "${NORM_ASSET_ID:-}" ]]; then
    NORM_ASSET_ARGS+=(--data.assets.asset-id "$NORM_ASSET_ID")
fi

prepare_norm() {
    local config_name="$1"
    if [[ "${SKIP_NORM_COMPUTE:-0}" == 1 ]]; then
        echo "Skipping norm computation; training will load the configured existing bundle."
        return
    fi
    local options=(--batch-size "${NORM_BATCH_SIZE:-32}" --num-workers "${NORM_NUM_WORKERS:-2}")
    if [[ "${RECOMPUTE_NORM:-0}" != 1 ]]; then
        options+=(--skip-existing)
    fi
    if [[ -n "${MAX_NORM_FRAMES:-}" ]]; then
        options+=(--max-frames "$MAX_NORM_FRAMES")
    fi
    "$PYTHON" -m scripts.compute_norm_stats "$config_name" "${NORM_ASSET_ARGS[@]}" "${options[@]}"
}
