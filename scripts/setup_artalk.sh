#!/usr/bin/env bash
set -euo pipefail

# Simple setup helper for ARTalk
# - Creates conda env from environment.yml (if conda is available)
# - Optionally installs GAGAvatar's rasterizer
# - Downloads model assets via build_resources.sh

ENV_NAME="ARTalk"
INSTALL_GAGA=1

usage() {
  echo "Usage: $0 [--no-gaga] [--yes]" >&2
  echo "  --no-gaga   Skip installing diff-gaussian-rasterization (mesh-only)" >&2
  echo "  --yes       Auto-confirm FLAME license prompt" >&2
}

AUTO_YES=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-gaga) INSTALL_GAGA=0; shift ;;
    --yes) AUTO_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "$0")"/.. && pwd)"
cd "$ROOT_DIR"

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] Conda not found. Please install Miniconda/Anaconda and re-run." >&2
  exit 1
fi

echo "[INFO] Creating/updating conda env '$ENV_NAME' from environment.yml ..."
conda env list | awk '{print $1}' | grep -qx "$ENV_NAME" || conda env create -f environment.yml

echo "[INFO] Ensuring env is up-to-date ..."
conda env update -n "$ENV_NAME" -f environment.yml --prune

if [[ "$INSTALL_GAGA" -eq 1 ]]; then
  echo "[INFO] Installing diff-gaussian-rasterization for GAGAvatar ..."
  TMPDIR="$(mktemp -d)"
  git clone --recurse-submodules https://github.com/xg-chu/diff-gaussian-rasterization "$TMPDIR/dgr"
  conda run -n "$ENV_NAME" python -m pip install "$TMPDIR/dgr"
  rm -rf "$TMPDIR"
else
  echo "[INFO] Skipping GAGAvatar rasterizer (mesh-only mode)."
fi

echo "[INFO] Downloading model assets ..."
if [[ "$AUTO_YES" -eq 1 ]]; then
  # Feed 'y' to the FLAME license prompt
  yes | bash ./build_resources.sh || true
else
  bash ./build_resources.sh
fi

echo
echo "[DONE] Setup complete."
echo "To use:"
echo "  conda activate $ENV_NAME"
echo "  python inference.py --run_app              # start Gradio demo"
echo "  python inference.py -a demo/eng1.wav -s natural_0 --clip_length 500  # CLI demo"
echo "Add --no_gaga to disable realistic avatars if rasterizer isn't installed."

