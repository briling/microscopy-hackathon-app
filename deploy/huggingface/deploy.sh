#!/usr/bin/env bash
# Upload the Lamina web app to a Hugging Face Docker Space.
# Usage, from the repository root:  bash deploy/huggingface/deploy.sh <hf-user-or-org>/<space-name>
set -euo pipefail
SPACE="${1:?give the Space id, e.g. keila-moral/lamina}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp -r "$ROOT/bmseg" "$ROOT/models" "$ROOT/examples" "$ROOT/web" "$ROOT/server.py" "$ROOT/requirements.txt" "$STAGE/"
cp "$ROOT/deploy/huggingface/Dockerfile" "$ROOT/deploy/huggingface/README.md" "$STAGE/"
find "$STAGE" -name "__pycache__" -prune -exec rm -rf {} +

uvx --from huggingface_hub hf repos create "$SPACE" --type space --sdk docker --public --exist-ok
uvx --from huggingface_hub hf upload "$SPACE" "$STAGE" . --type space --commit-message "Deploy Lamina web app"
echo "Done. The Space builds in a few minutes: https://huggingface.co/spaces/$SPACE"
