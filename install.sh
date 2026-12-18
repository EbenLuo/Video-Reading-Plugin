#!/usr/bin/env bash
set -euo pipefail

SKIP_PIP=0
TARGET_DIR="${HOME}/.gemini/config/plugins/video-reading-plugin"

for arg in "$@"; do
  case "$arg" in
    --skip-pip) SKIP_PIP=1 ;;
    --target=*) TARGET_DIR="${arg#*=}" ;;
  esac
done

SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$(command -v python3 || command -v python)"

echo "==> Video-Reading-Plugin Global Installer"
echo "    Source : ${SOURCE_ROOT}"
echo "    Target : ${TARGET_DIR}"

if [[ "${SKIP_PIP}" -eq 0 ]]; then
  echo "==> Installing Python dependencies..."
  "${PYTHON_BIN}" -m pip install -r "${SOURCE_ROOT}/requirements.txt"
fi

mkdir -p "${TARGET_DIR}"

for item in plugin.json mcp_config.json README.md LICENSE requirements.txt assets server rules skills; do
  if [[ -e "${SOURCE_ROOT}/${item}" ]]; then
    rm -rf "${TARGET_DIR}/${item}"
    cp -R "${SOURCE_ROOT}/${item}" "${TARGET_DIR}/${item}"
  fi
done

# Ensure python3 compatibility on macOS/Linux if 'python' alias is absent
if ! command -v python >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
  sed -i.bak 's/"command": "python"/"command": "python3"/' "${TARGET_DIR}/mcp_config.json"
  rm -f "${TARGET_DIR}/mcp_config.json.bak"
fi

find "${TARGET_DIR}" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

echo "==> Installed successfully to: ${TARGET_DIR}"
