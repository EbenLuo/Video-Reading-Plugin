#!/usr/bin/env bash
set -euo pipefail

SKIP_PIP=0
ENABLE_L3=0
SKIP_L3_PIP=0
L3_PYTHON=""
TARGET_DIR="${HOME}/.gemini/config/plugins/video-reading-plugin"
DATA_DIR="${HOME}/.gemini/antigravity/plugin_data/video-reading-plugin"

for arg in "$@"; do
  case "$arg" in
    --skip-pip) SKIP_PIP=1 ;;
    --enable-l3) ENABLE_L3=1 ;;
    --skip-l3-pip) SKIP_L3_PIP=1 ;;
    --l3-python=*) L3_PYTHON="${arg#*=}" ;;
    --target=*) TARGET_DIR="${arg#*=}" ;;
    --data-dir=*) DATA_DIR="${arg#*=}" ;;
  esac
done

SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$(command -v python3 || command -v python)"

echo "==> Video-Reading-Plugin Global Installer (v2.3.0 Dual-Env Ready)"
echo "    Source : ${SOURCE_ROOT}"
echo "    Target : ${TARGET_DIR}"

if [[ "${SKIP_PIP}" -eq 0 ]]; then
  echo "==> Installing lightweight host Python dependencies..."
  "${PYTHON_BIN}" -m pip install -r "${SOURCE_ROOT}/requirements.txt"
fi

mkdir -p "${TARGET_DIR}"

for item in plugin.json mcp_config.json README.md LICENSE requirements.txt requirements-l3.txt assets server rules skills; do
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

# Optional Plan-1 Dual-Env L3 GPU Worker registration
if [[ "${ENABLE_L3}" -eq 1 || -n "${L3_PYTHON}" ]]; then
  RESOLVED_L3=""
  if [[ -n "${L3_PYTHON}" ]]; then
    if [[ ! -x "${L3_PYTHON}" ]]; then
      echo "ERROR: Specified --l3-python is not executable: ${L3_PYTHON}" >&2
      exit 1
    fi
    RESOLVED_L3="${L3_PYTHON}"
  elif [[ -x "${TARGET_DIR}/.venv-l3/bin/python" ]]; then
    RESOLVED_L3="${TARGET_DIR}/.venv-l3/bin/python"
  elif [[ -x "${SOURCE_ROOT}/.venv-l3/bin/python" ]]; then
    RESOLVED_L3="${SOURCE_ROOT}/.venv-l3/bin/python"
  elif command -v python3.12 >/dev/null 2>&1; then
    RESOLVED_L3="$(command -v python3.12)"
  fi

  if [[ -n "${RESOLVED_L3}" ]]; then
    if [[ "${ENABLE_L3}" -eq 1 && "${SKIP_L3_PIP}" -eq 0 ]]; then
      if [[ ! -f "$(dirname "$(dirname "${RESOLVED_L3}")")/pyvenv.cfg" ]]; then
        VENV_DIR="${TARGET_DIR}/.venv-l3"
        if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
          "${RESOLVED_L3}" -m venv "${VENV_DIR}"
        fi
        RESOLVED_L3="${VENV_DIR}/bin/python"
      fi
      if ! "${RESOLVED_L3}" -c "import torch, av, transformers, mediapipe, ultralytics" >/dev/null 2>&1; then
        "${RESOLVED_L3}" -m pip install -r "${SOURCE_ROOT}/requirements-l3.txt"
      fi
      PYTHONPATH="${TARGET_DIR}/server" "${RESOLVED_L3}" -m l3.weights_fetch || true
    fi
    mkdir -p "${DATA_DIR}"
    "${PYTHON_BIN}" -c "import json,sys; open(sys.argv[1],'w',encoding='utf-8').write(json.dumps({'enabled':True,'python_exe':sys.argv[2],'note':'Plan-1 decoupled L3 GPU worker'},indent=2))" "${DATA_DIR}/l3_config.json" "${RESOLVED_L3}"
    echo "    Registered L3 GPU worker: ${RESOLVED_L3}"
  else
    echo "WARNING: python3.12 / .venv-l3 not found; skipping L3 worker registration." >&2
  fi
fi

find "${TARGET_DIR}/server" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

echo "==> Installed successfully to: ${TARGET_DIR}"
