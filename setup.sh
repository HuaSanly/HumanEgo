#!/usr/bin/env bash
# ==============================================================================
# HumanEgo — One-Click Environment Setup
# ==============================================================================
#
# Usage:
#   git clone https://github.com/TX-Leo/HumanEgo.git
#   cd HumanEgo
#   conda create -n humanego python=3.11 -y
#   conda activate humanego
#   bash setup.sh
#
# What this script does:
#   [1] Verify conda environment is active
#   [2] Install numpy + chumpy (special build order)
#   [3] Install core dependencies from requirements.txt
#   [4] Install git-based packages (CoTracker, Orient-Anything)
#   [5] Install hand tracking packages (MediaPipe, WiLoR, HaMeR)
#   [6] Patch chumpy & HaMeR for compatibility
#   [7] Verify all imports
#
# Install options (env vars). Defaults are tuned for the most common path —
# downloading our precomputed HumanEgo dataset and training — so robot hardware
# and hand-tracking packages are SKIPPED and no model weights are pre-downloaded.
# Opt back in per-run by flipping a flag:
#   SKIP_HARDWARE=1  (default)  skip pyrealsense2 & trossen-arm;  set 0 to install
#   SKIP_HAND=1      (default)  skip MediaPipe / WiLoR / HaMeR;   set 0 to install
#   PREDOWNLOAD=0    (default)  don't pre-download weights;       set 1 to fetch now
#
# Examples:
#   SKIP_HAND=0 bash setup.sh                  # + MediaPipe/WiLoR/HaMeR (only for the hand-tracking ablation; the released aria_mps pipeline does NOT need them)
#   SKIP_HARDWARE=0 SKIP_HAND=0 bash setup.sh  # full install (robot + camera + hands)
#
# ==============================================================================

set -euo pipefail

# Inference must be installed in a dedicated, activated Conda environment.
if [[ "${1:-}" == "inference" ]]; then
    if [[ $# -ne 1 ]]; then
        echo "Usage: conda activate <inference-env> && bash setup.sh inference" >&2
        exit 2
    fi
    if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-}" == "base" ]]; then
        echo "Activate a dedicated Conda environment with Python 3.12 first." >&2
        exit 1
    fi
    project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    inference_python="$CONDA_PREFIX/bin/python"
    if [[ ! -x "$inference_python" ]]; then
        echo "Python not found in active Conda environment: $CONDA_PREFIX" >&2
        exit 1
    fi
    "$inference_python" -c 'import os, sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 required"; assert os.path.realpath(sys.prefix) == os.path.realpath(os.environ["CONDA_PREFIX"]), "Python is not running in the active Conda environment"'
    echo "Installing inference dependencies into Conda environment: $CONDA_PREFIX"
    "$inference_python" -m pip install 'pip==26.2.2' 'setuptools==81.0.0'
    "$inference_python" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
    SAM2_BUILD_CUDA=0 "$inference_python" -m pip install --no-build-isolation -r "$project_root/inference/requirements.txt"
    "$inference_python" -m pip install --no-deps "$project_root"
    "$inference_python" -m pip check
    "$inference_python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
    exit 0
elif [[ $# -gt 0 ]]; then
    echo "Usage: bash setup.sh [inference]" >&2
    exit 2
fi

# ── Colors ──
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
_SETUP_T0=$(date +%s); _STEP_T0=""
step()  {
    if [ -n "$_STEP_T0" ]; then echo -e "${GREEN}   ✓ previous step done in $(( $(date +%s) - _STEP_T0 ))s${NC}"; fi
    echo -e "\n${BLUE}══════════════════════════════════════════${NC}"; echo -e "${BLUE} $*${NC}"; echo -e "${BLUE}══════════════════════════════════════════${NC}"
    _STEP_T0=$(date +%s)
}

# ── Project Root ──
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"
PROJECT_TMP="$PROJECT_ROOT/tmp"
mkdir -p "$PROJECT_TMP"
export TMPDIR="$PROJECT_TMP" TEMP="$PROJECT_TMP" TMP="$PROJECT_TMP"
info "Project root: $PROJECT_ROOT"

# ── Install options (single source of truth; see header for descriptions) ──
# Lightweight by default: skip robot hardware + hand tracking, no weight pre-download.
# Override per-run, e.g.:  SKIP_HARDWARE=0 SKIP_HAND=0 bash setup.sh
SKIP_HARDWARE="${SKIP_HARDWARE:-1}"
SKIP_HAND="${SKIP_HAND:-1}"
PREDOWNLOAD="${PREDOWNLOAD:-0}"

# ==============================================================================
# [1/7] Verify Conda Environment
# ==============================================================================
step "[1/7] Verifying conda environment"

if [ -z "${CONDA_DEFAULT_ENV:-}" ] || [ "$CONDA_DEFAULT_ENV" = "base" ]; then
    error "No conda environment is active (or you're in 'base').
Please run:
  conda create -n humanego python=3.11 -y
  conda activate humanego
  bash setup.sh"
fi

PYTHON="$(which python)"
PIP="$(which pip)"
info "Active conda env: $CONDA_DEFAULT_ENV"
info "Python: $($PYTHON --version) at $PYTHON"

# ==============================================================================
# [2/7] Install numpy + chumpy first (special build order)
# ==============================================================================
step "[2/7] Installing numpy and chumpy (requires special build order)"

$PIP install numpy
info "NumPy installed: $($PYTHON -c 'import numpy; print(numpy.__version__)')"

# chumpy needs numpy already installed and --no-build-isolation
# chumpy 0.70 — required by smplx/hamer/wilor for MANO hand model
$PIP install --no-build-isolation chumpy
# Don't `import chumpy` here: chumpy 0.70 uses inspect.getargspec (removed in Python
# 3.11) and only imports cleanly AFTER the patch in step [6/7]. Confirm via pip
# metadata so the install doesn't print a scary (but harmless) traceback.
info "chumpy installed: $($PIP show chumpy 2>/dev/null | awk '/^Version:/{print $2}') (made importable by the patch in step [6/7])"

# ==============================================================================
# [3/7] Core dependencies from requirements.txt
# ==============================================================================
step "[3/7] Installing core dependencies from requirements.txt"

# --- Project Aria packages: force exact versions, ignore dependency conflicts ---
info "Installing projectaria-tools and projectaria-client-sdk (--no-deps to avoid conflicts)..."
$PIP install --no-deps projectaria-tools==1.7.1
$PIP install --no-deps projectaria-client-sdk==1.1.0

# If no hardware (no robot/camera), filter out those packages
# Always filter out projectaria-tools/client-sdk (already installed above with --no-deps)
FILTER_PATTERN="^projectaria-tools|^projectaria-client-sdk"
if [ "$SKIP_HARDWARE" = "1" ]; then
    info "SKIP_HARDWARE=1 — filtering out pyrealsense2 and trossen-arm"
    FILTER_PATTERN="$FILTER_PATTERN|^pyrealsense2|^trossen-arm"
fi
FILTERED_REQS="$PROJECT_TMP/requirements_filtered.txt"
grep -v -E "$FILTER_PATTERN" requirements.txt > "$FILTERED_REQS"
$PIP install -r "$FILTERED_REQS"
rm -f "$FILTERED_REQS"

# Ensure numpy didn't get downgraded
NUMPY_VER=$($PYTHON -c "import numpy; print(numpy.__version__)")
info "NumPy after install: $NUMPY_VER"

info "[3/7] Core dependencies installed"

# ==============================================================================
# [4/7] Git-based packages (CoTracker, Orient-Anything)
# ==============================================================================
step "[4/7] Installing git-based packages"

# --- CoTracker (Facebook Research) ---
info "Installing CoTracker (from GitHub)..."
$PIP install "cotracker @ git+https://github.com/facebookresearch/co-tracker.git"

# --- Orient-Anything V2 (object orientation estimator) ---
info "Installing Orient-Anything V2 (from GitHub)..."
$PIP install "orient-anything @ git+https://github.com/TX-Leo/orient-anything.git"

info "[4/7] Git-based packages installed"

# ==============================================================================
# [5/7] Hand tracking packages (MediaPipe / WiLoR / HaMeR)
# ==============================================================================
if [ "$SKIP_HAND" = "1" ]; then
    step "[5/7] Skipping hand tracking packages (SKIP_HAND=1)"
else
    step "[5/7] Installing hand tracking packages"

    # --- MediaPipe ---
    info "Installing mediapipe..."
    $PIP install mediapipe

    # --- WiLoR-mini (--no-deps to avoid overwriting torch/ultralytics) ---
    info "Installing wilor-mini (from GitHub, --no-deps)..."
    $PIP install --no-deps "wilor-mini @ git+https://github.com/warmshao/WiLoR-mini.git"

    # --- HaMeR (--no-deps to avoid pulling detectron2/mmcv) ---
    info "Installing hamer (from GitHub, --no-deps)..."
    $PIP install --no-deps "hamer @ git+https://github.com/geopavlakos/hamer.git"

    # --- easy_ViTPose (ViTPose hand detector for HaMeR, replaces MediaPipe) ---
    info "Installing easy_ViTPose (from GitHub)..."
    $PIP install "easy_ViTPose @ git+https://github.com/JunkyByte/easy_ViTPose.git"

    # --- Indirect dependencies needed by WiLoR/HaMeR/ViTPose ---
    info "Installing indirect dependencies for hand tracking..."
    $PIP install yacs pytorch-lightning gdown xtcocotools webdataset filterpy ffmpeg-python

    # Ensure numpy version didn't change
    NUMPY_NOW=$($PYTHON -c "import numpy; print(numpy.__version__)")
    if [ "$NUMPY_NOW" != "$NUMPY_VER" ]; then
        warn "numpy changed from $NUMPY_VER to $NUMPY_NOW, restoring..."
        $PIP install "numpy==$NUMPY_VER"
    fi

    info "[5/7] Hand tracking packages installed"
fi

# ==============================================================================
# [6/7] Patches
# ==============================================================================
step "[6/7] Applying compatibility patches"

PYVER=$($PYTHON -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
SITE_PACKAGES="$($PYTHON -c 'import site; print(site.getsitepackages()[0])')"

# --- Patch chumpy for Python 3.11+ / NumPy 2.x ---
CHUMPY_DIR="$SITE_PACKAGES/chumpy"
if [ -d "$CHUMPY_DIR" ]; then
    # Fix getargspec -> getfullargspec (removed in Python 3.11)
    if grep -q 'inspect\.getargspec' "$CHUMPY_DIR/ch.py" 2>/dev/null; then
        info "Patching chumpy/ch.py: getargspec -> getfullargspec"
        sed -i 's/inspect\.getargspec/inspect.getfullargspec/g' "$CHUMPY_DIR/ch.py"
    else
        info "chumpy/ch.py already patched"
    fi

    # Fix removed numpy type aliases
    if grep -q "from numpy import bool" "$CHUMPY_DIR/__init__.py" 2>/dev/null; then
        info "Patching chumpy/__init__.py: removing deprecated numpy imports"
        sed -i 's/^from numpy import bool, int, float, complex, object, unicode, str, nan, inf$/from numpy import nan, inf/' "$CHUMPY_DIR/__init__.py"
    else
        info "chumpy/__init__.py already patched"
    fi
else
    warn "chumpy not found at $CHUMPY_DIR, skipping patches"
fi

# --- Patch HaMeR vitdet_dataset.py (suppress debug print) ---
if [ "$SKIP_HAND" != "1" ]; then
    HAMER_VITDET=$($PYTHON -c "
try:
    import hamer.datasets.vitdet_dataset as m
    print(m.__file__)
except:
    pass
" 2>/dev/null || echo "")

    if [ -n "$HAMER_VITDET" ] && [ -f "$HAMER_VITDET" ]; then
        if grep -q "print(f'{downsampling_factor=}')" "$HAMER_VITDET" 2>/dev/null; then
            info "Patching HaMeR vitdet_dataset.py: commenting out debug print"
            sed -i "s/print(f'{downsampling_factor=}')/# print(f'{downsampling_factor=}')/" "$HAMER_VITDET"
        else
            info "HaMeR vitdet_dataset.py already patched"
        fi
    fi
fi

info "[6/7] Patches applied"

# ==============================================================================
# [7/7] Verification
# ==============================================================================
step "[7/7] Verifying installation"

VERIFY_OK=true

check_import() {
    local name="$1"
    local code="$2"
    if $PYTHON -c "$code" 2>/dev/null; then
        echo -e "  ${GREEN}✓${NC} $name"
    else
        echo -e "  ${RED}✗${NC} $name"
        VERIFY_OK=false
    fi
}

echo ""
info "=== Core Packages ==="
check_import "torch (CUDA)"          "import torch; assert torch.cuda.is_available(), 'no CUDA'"
check_import "torchvision"           "import torchvision"
check_import "numpy"                 "import numpy"
check_import "scipy"                 "import scipy"
check_import "opencv"                "import cv2"
check_import "open3d"                "import open3d"
check_import "PIL"                   "from PIL import Image"

echo ""
info "=== ML Models ==="
check_import "transformers"          "import transformers"
check_import "sam2"                  "import sam2"
check_import "diffusers"             "import diffusers"
check_import "timm"                  "import timm"
check_import "rembg"                 "import rembg"
check_import "onnxruntime"           "import onnxruntime"
check_import "xformers"              "import xformers"
check_import "ultralytics"           "import ultralytics"

echo ""
info "=== Git Packages ==="
check_import "cotracker"             "import cotracker"
check_import "orient-anything"       "import orient_anything; from orient_anything.vision_tower import VGGT_OriAny_Ref"

echo ""
info "=== Project Aria ==="
check_import "projectaria-tools"     "import projectaria_tools"

echo ""
info "=== Config & Utils ==="
check_import "omegaconf"             "import omegaconf"
check_import "hydra"                 "import hydra"
check_import "wandb"                 "import wandb"
check_import "gradio"                "import gradio"
check_import "rich"                  "import rich"
check_import "pydantic"              "import pydantic"

echo ""
info "=== 3D / Pose ==="
check_import "roma"                  "import roma"
check_import "smplx"                 "import smplx"
check_import "chumpy"                "import chumpy"
check_import "pyrender"              "import pyrender"

if [ "$SKIP_HARDWARE" != "1" ]; then
    echo ""
    info "=== Hardware ==="
    check_import "pyrealsense2"      "import pyrealsense2"
    check_import "trossen_arm"       "import trossen_arm"
fi

if [ "$SKIP_HAND" != "1" ]; then
    echo ""
    info "=== Hand Tracking ==="
    check_import "mediapipe"         "import mediapipe"
    check_import "wilor-mini"        "from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline"
    check_import "hamer"             "import hamer"
    check_import "easy_ViTPose"      "from easy_ViTPose import VitInference"
fi

echo ""
info "=== HumanEgo Modules ==="
cd "$PROJECT_ROOT"
check_import "preprocess.OrientAnything"  "from preprocess.OrientAnything import estimate_frame_pca1, estimate_frame_vlm, ORIENT_ANYTHING_AVAILABLE; assert ORIENT_ANYTHING_AVAILABLE"
check_import "utils.utils_math"           "from utils.utils_math import rotmat_to_o6d, normalize_o6d"
check_import "utils.utils_io"             "from utils.utils_io import load_cfg"

# ==============================================================================
# Optional: Pre-download model weights
# ==============================================================================
if [ "$PREDOWNLOAD" = "1" ]; then
    step "Pre-downloading model weights..."
    $PYTHON -c "
from huggingface_hub import hf_hub_download

print('  Downloading hand_landmarker.task ...')
hf_hub_download(repo_id='Leo-TX/mediapipe-hand', filename='hand_landmarker.task')

for f in ['hamer.ckpt', 'model_config.yaml', 'dataset_config.yaml', 'mano_mean_params.npz']:
    print(f'  Downloading {f} ...')
    hf_hub_download(repo_id='Leo-TX/hamer', filename=f)

print('  Downloading MANO_RIGHT.pkl ...')
hf_hub_download(repo_id='warmshao/WiLoR-mini', subfolder='pretrained_models', filename='MANO_RIGHT.pkl')

print('  Downloading Orient-Anything V2 checkpoint ...')
hf_hub_download(repo_id='Viglong/OriAnyV2_ckpt', filename='demo_ckpts/rotmod_realrotaug_best.pt', repo_type='model')

print('  Downloading ViTPose-H wholebody checkpoint ...')
hf_hub_download(repo_id='JunkyByte/easy_ViTPose', filename='torch/wholebody/vitpose-h-wholebody.pth')

print('  Downloading YOLOv8s for ViTPose ...')
hf_hub_download(repo_id='JunkyByte/easy_ViTPose', filename='yolov8/yolov8s.pt')

print('Done!')
" || warn "Pre-download failed (models will be auto-downloaded on first run)"
fi

# ==============================================================================
# Summary
# ==============================================================================
echo ""
if [ "$VERIFY_OK" = true ]; then
    step "✓ Setup Complete!"
    echo ""
    echo "  Environment:  $CONDA_DEFAULT_ENV"
    echo "  Total time:   $(( ($(date +%s) - _SETUP_T0) / 60 ))m $(( ($(date +%s) - _SETUP_T0) % 60 ))s"
    echo "  Python:       $($PYTHON --version)"
    echo "  PyTorch:      $($PYTHON -c 'import torch; print(torch.__version__)')"
    echo "  CUDA:         $($PYTHON -c 'import torch; print(torch.version.cuda)')"
    echo "  NumPy:        $($PYTHON -c 'import numpy; print(numpy.__version__)')"
    echo ""
    echo "  All packages verified successfully!"
    echo ""
    echo "  Quick start:"
    echo "    conda activate $CONDA_DEFAULT_ENV"
    echo "    python scripts/download_data.py --task serve_bread --num 2 --input-only   # download example data"
    echo "    python -m preprocess.Preprocess --mps_path ./data/serve_bread/aria/mps_serve_bread_000_vrs --task serve_bread   # preprocess"
    echo "    python -m training.FlowMatchingTrainer --task serve_bread --use_cfg --job HumanEgo   # train"
    echo ""
else
    step "⚠ Setup finished with some warnings"
    echo ""
    echo "  Some packages failed verification. Check the ✗ marks above."
    echo "  Common fixes:"
    echo "    - GPU not available: ensure NVIDIA drivers are installed"
    echo "    - Hardware (pyrealsense2/trossen-arm): skipped by default; SKIP_HARDWARE=0 to install"
    echo "    - Hand tracking (MediaPipe/WiLoR/HaMeR): skipped by default; SKIP_HAND=0 to install"
    echo ""
fi