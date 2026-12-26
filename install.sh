#!/usr/bin/env bash
set -euo pipefail

SKIP_PIP=0
ENABLE_L3=0
SKIP_L3_PIP=0
L3_PYTHON=""
TARGET_DIR="${HOME}/.gemini/config/plugins/video-reading-plugin"
DATA_DIR="${HOME}/.gemini/antigravity/plugin_data/video-reading-plugin"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-pip) SKIP_PIP=1; shift ;;
    --enable-l3) ENABLE_L3=1; shift ;;
    --skip-l3-pip) SKIP_L3_PIP=1; shift ;;
    --l3-python=*) L3_PYTHON="${1#*=}"; shift ;;
    --l3-python)
      [[ $# -ge 2 ]] || { echo "ERROR: --l3-python requires a path argument" >&2; exit 2; }
      L3_PYTHON="$2"; shift 2 ;;
    --target=*) TARGET_DIR="${1#*=}"; shift ;;
    --target)
      [[ $# -ge 2 ]] || { echo "ERROR: --target requires a path argument" >&2; exit 2; }
      TARGET_DIR="$2"; shift 2 ;;
    --data-dir=*) DATA_DIR="${1#*=}"; shift ;;
    --data-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --data-dir requires a path argument" >&2; exit 2; }
      DATA_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: ./install.sh [--skip-pip] [--enable-l3] [--skip-l3-pip] [--l3-python PATH] [--target DIR] [--data-dir DIR]"
      exit 0 ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

SOURCE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$(command -v python3 || command -v python)"

echo "==> Video-Reading-Plugin Global Installer (v2.5.0 Dual-Env Active Foveation Ready)"
echo "    Source     : ${SOURCE_ROOT}"
echo "    Target     : ${TARGET_DIR}"
echo "    Host Python: ${PYTHON_BIN}"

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

# Pin the exact resolved host Python interpreter in mcp_config.json so python vs python3 PATH drift never breaks MCP startup
"${PYTHON_BIN}" -c "import json,sys; p=sys.argv[1]; cfg=json.load(open(p,encoding='utf-8')); cfg.setdefault('mcpServers',{}).setdefault('video-reading-server',{})['command']=sys.argv[2]; open(p,'w',encoding='utf-8').write(json.dumps(cfg,indent=2,ensure_ascii=False))" "${TARGET_DIR}/mcp_config.json" "${PYTHON_BIN}"

is_l3_ready() {
  local py="$1"
  "${py}" -c "import torch, av, transformers, mediapipe, ultralytics; from mediapipe.tasks.python.vision import HandLandmarker; from ultralytics import YOLOE" >/dev/null 2>&1
}

has_cuda_torch() {
  local py="$1"
  "${py}" -c "import torch; assert torch.version.cuda" >/dev/null 2>&1
}

# Optional Plan-1 Dual-Env L3 GPU Worker registration & upgrade
if [[ "${ENABLE_L3}" -eq 1 || -n "${L3_PYTHON}" ]]; then
  RESOLVED_L3=""
  if [[ -n "${L3_PYTHON}" ]]; then
    if [[ ! -x "${L3_PYTHON}" ]]; then
      echo "ERROR: Specified --l3-python is not executable: ${L3_PYTHON}" >&2
      exit 1
    fi
    RESOLVED_L3="$("${PYTHON_BIN}" -c "import os,sys; print(os.path.abspath(sys.argv[1]))" "${L3_PYTHON}")"
  elif [[ -f "${DATA_DIR}/l3_config.json" ]]; then
    EXISTING_L3="$("${PYTHON_BIN}" -c "import json,os,sys; p=json.load(open(sys.argv[1],encoding='utf-8')).get('python_exe',''); print(os.path.abspath(p) if p and os.access(p,os.X_OK) else '')" "${DATA_DIR}/l3_config.json" 2>/dev/null || true)"
    [[ -n "${EXISTING_L3}" ]] && RESOLVED_L3="${EXISTING_L3}"
  fi

  if [[ -z "${RESOLVED_L3}" ]]; then
    SIBLING_L3="$(dirname "${SOURCE_ROOT}")/Video-Reading-Plugin-L3/.venv-l3/bin/python"
    if [[ -x "${TARGET_DIR}/.venv-l3/bin/python" ]]; then
      RESOLVED_L3="${TARGET_DIR}/.venv-l3/bin/python"
    elif [[ -x "${SOURCE_ROOT}/.venv-l3/bin/python" ]]; then
      RESOLVED_L3="${SOURCE_ROOT}/.venv-l3/bin/python"
    elif [[ -x "${SIBLING_L3}" ]]; then
      RESOLVED_L3="${SIBLING_L3}"
    elif command -v python3.12 >/dev/null 2>&1; then
      RESOLVED_L3="$(command -v python3.12)"
    fi
  fi

  if [[ -n "${RESOLVED_L3}" ]]; then
    SHOULD_REGISTER=1
    OS_NAME="$(uname -s || true)"
    NEED_CUDA=0
    [[ "${OS_NAME}" == "Linux" ]] && NEED_CUDA=1

    L3_READY=0
    if is_l3_ready "${RESOLVED_L3}"; then
      if [[ "${NEED_CUDA}" -eq 0 ]] || has_cuda_torch "${RESOLVED_L3}"; then
        L3_READY=1
      fi
    fi

    if [[ "${L3_READY}" -eq 0 ]]; then
      if [[ "${SKIP_L3_PIP}" -eq 1 ]]; then
        if [[ -z "${L3_PYTHON}" ]]; then
          echo "WARNING: Found bare Python (${RESOLVED_L3}) without L3 packages and --skip-l3-pip was set; skipping l3_config.json registration." >&2
          SHOULD_REGISTER=0
        fi
      else
        if [[ ! -f "$(dirname "$(dirname "${RESOLVED_L3}")")/pyvenv.cfg" ]]; then
          VENV_DIR="${TARGET_DIR}/.venv-l3"
          if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
            "${RESOLVED_L3}" -m venv "${VENV_DIR}"
          fi
          RESOLVED_L3="${VENV_DIR}/bin/python"
        fi
        if [[ "${NEED_CUDA}" -eq 1 ]] && ! has_cuda_torch "${RESOLVED_L3}"; then
          echo "    Installing PyTorch CUDA 13.0 into ${RESOLVED_L3}..."
          "${RESOLVED_L3}" -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 torchvision==0.29.1+cu130
        fi
        "${RESOLVED_L3}" -m pip install -r "${SOURCE_ROOT}/requirements-l3.txt"
      fi
    fi

    if [[ "${SKIP_L3_PIP}" -eq 0 && "${SHOULD_REGISTER}" -eq 1 ]]; then
      PYTHONPATH="${TARGET_DIR}/server" "${RESOLVED_L3}" -m l3.weights_fetch --include-depth || true
    fi

    if [[ "${SHOULD_REGISTER}" -eq 1 ]]; then
      mkdir -p "${DATA_DIR}"
      "${PYTHON_BIN}" -c "import json,sys; open(sys.argv[1],'w',encoding='utf-8').write(json.dumps({'enabled':True,'python_exe':sys.argv[2],'note':'Plan-1 decoupled L3 GPU worker'},indent=2))" "${DATA_DIR}/l3_config.json" "${RESOLVED_L3}"
      echo "    Registered L3 GPU worker: ${RESOLVED_L3}"
    fi
  else
    echo "WARNING: python3.12 / .venv-l3 not found; skipping L3 worker registration." >&2
  fi
else
  # Zero-network auto-registration when an already-built .venv-l3 exists and no valid/disabled l3_config.json is present
  HAS_VALID_L3_CFG=0
  if [[ -f "${DATA_DIR}/l3_config.json" ]]; then
    HAS_VALID_L3_CFG="$("${PYTHON_BIN}" -c "import json,os,sys
try:
  c=json.load(open(sys.argv[1],encoding='utf-8'))
  p=c.get('python_exe','')
  print(1 if (c.get('enabled') is False or (p and os.access(p,os.X_OK))) else 0)
except Exception:
  print(0)" "${DATA_DIR}/l3_config.json")"
  fi
  if [[ "${HAS_VALID_L3_CFG}" -eq 0 ]]; then
    SIBLING_L3="$(dirname "${SOURCE_ROOT}")/Video-Reading-Plugin-L3/.venv-l3/bin/python"
    for cand_py in "${TARGET_DIR}/.venv-l3/bin/python" "${SOURCE_ROOT}/.venv-l3/bin/python" "${SIBLING_L3}"; do
      if [[ -x "${cand_py}" ]] && is_l3_ready "${cand_py}"; then
        ABS_CAND="$("${PYTHON_BIN}" -c "import os,sys; print(os.path.abspath(sys.argv[1]))" "${cand_py}")"
        mkdir -p "${DATA_DIR}"
        "${PYTHON_BIN}" -c "import json,sys; open(sys.argv[1],'w',encoding='utf-8').write(json.dumps({'enabled':True,'python_exe':sys.argv[2],'note':'Auto-registered pre-built L3 GPU worker'},indent=2))" "${DATA_DIR}/l3_config.json" "${ABS_CAND}"
        echo "    Auto-registered existing ready L3 GPU worker: ${ABS_CAND}"
        break
      fi
    done
  fi
fi

find "${TARGET_DIR}/server" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

echo "==> Installed successfully to: ${TARGET_DIR}"
