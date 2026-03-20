#!/usr/bin/env bash
# =============================================================================
# setup_and_train.sh — SmolTrans full pipeline
# =============================================================================
# Usage:
#   chmod +x setup_and_train.sh
#   ./setup_and_train.sh
#
# What it does:
#   1. Creates virtualenv + installs requirements
#   2. Creates project folder structure
#   3. Trains tokenizer → saves to models/tokenizer/
#   4. Launches training in nohup → logs to logs/train.log
#   5. Model checkpoints save to models/checkpoints/
#   6. Final model saves to models/final/
#
# Monitor training:
#   tail -f logs/train.log
#   tensorboard --logdir models/checkpoints/tensorboard
# =============================================================================

set -euo pipefail   # exit on error, unset var, pipe failure

# ── Colours for output ────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Colour

log_info()    { echo -e "${GREEN}[INFO]${NC}  $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*"; }
log_section() { echo -e "\n${BLUE}══════════════════════════════════════════${NC}"; \
                echo -e "${BLUE}  $*${NC}"; \
                echo -e "${BLUE}══════════════════════════════════════════${NC}"; }

# ── Project root — directory containing this script ───────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
log_info "Project root: $SCRIPT_DIR"

# ── Configurable paths ────────────────────────────────────────────────────────
VENV_DIR="$SCRIPT_DIR/.venv"
MODELS_DIR="$SCRIPT_DIR/models"
TOKENIZER_DIR="$MODELS_DIR/tokenizer"
CHECKPOINTS_DIR="$MODELS_DIR/checkpoints"
FINAL_MODEL_DIR="$MODELS_DIR/final"
LOGS_DIR="$SCRIPT_DIR/logs"
NOHUP_LOG="$LOGS_DIR/train.log"
REQUIREMENTS_FILE="$SCRIPT_DIR/requirements.txt"

# Script locations — adjust if your files are in a subdirectory
TOKENIZER_SCRIPT="$SCRIPT_DIR/model/tokenizer.py"
TRAIN_SCRIPT="$SCRIPT_DIR/train.py"

# ── Training args — edit these as needed ─────────────────────────────────────
SMOKE_TEST=false           # set to true for a quick 100-sample test run
NUM_GPUS=2                 # number of GPUs for accelerate launch

# =============================================================================
# STEP 1 — Check system requirements
# =============================================================================
log_section "Step 1: Checking system requirements"

# Python 3.10+
if ! command -v python3 &>/dev/null; then
    log_error "python3 not found. Please install Python 3.10+"
    exit 1
fi

PYTHON_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
log_info "Python version: $PYTHON_VERSION"

PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)
if [ "$PYTHON_MAJOR" -lt 3 ] || { [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]; }; then
    log_error "Python 3.10+ required, got $PYTHON_VERSION"
    exit 1
fi

# GPU check
if command -v nvidia-smi &>/dev/null; then
    GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
    log_info "GPUs detected: $GPU_COUNT"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | \
        while IFS= read -r line; do log_info "  GPU: $line"; done
    if [ "$GPU_COUNT" -lt "$NUM_GPUS" ]; then
        log_warn "Expected $NUM_GPUS GPUs but found $GPU_COUNT — adjusting NUM_GPUS"
        NUM_GPUS=$GPU_COUNT
    fi
else
    log_warn "nvidia-smi not found — training will run on CPU (slow)"
    NUM_GPUS=0
fi

# =============================================================================
# STEP 2 — Create virtual environment
# =============================================================================
log_section "Step 2: Creating virtual environment"

if [ -d "$VENV_DIR" ]; then
    log_warn "Virtualenv already exists at $VENV_DIR — skipping creation"
else
    log_info "Creating virtualenv at $VENV_DIR ..."
    python3 -m venv "$VENV_DIR"
    log_info "Virtualenv created"
fi

# Activate venv
source "$VENV_DIR/bin/activate"
log_info "Virtualenv activated: $(which python)"

# Upgrade pip silently
pip install --upgrade pip --quiet

# =============================================================================
# STEP 3 — Install requirements
# =============================================================================
log_section "Step 3: Installing requirements"

# Write requirements.txt if it doesn't exist
if [ ! -f "$REQUIREMENTS_FILE" ]; then
    log_info "requirements.txt not found — creating it..."
    cat > "$REQUIREMENTS_FILE" << 'EOF'
# SmolTrans requirements
# Attention is All You Need reproduction

torch>=2.2.0
transformers>=4.40.0
datasets>=2.19.0
tokenizers>=0.19.0
accelerate>=0.29.0
evaluate>=0.4.0
sacrebleu>=2.4.0
tensorboard>=2.16.0
huggingface_hub>=0.22.0
safetensors>=0.4.0
EOF
    log_info "requirements.txt created"
fi

log_info "Installing from requirements.txt ..."
pip install -r "$REQUIREMENTS_FILE" --quiet
log_info "All requirements installed"

# Verify accelerate is available
if ! python -c "import accelerate" &>/dev/null; then
    log_error "accelerate failed to install"
    exit 1
fi
log_info "accelerate: $(python -c 'import accelerate; print(accelerate.__version__)')"
log_info "torch:       $(python -c 'import torch; print(torch.__version__)')"
log_info "transformers: $(python -c 'import transformers; print(transformers.__version__)')"

# =============================================================================
# STEP 4 — Create folder structure
# =============================================================================
log_section "Step 4: Creating folder structure"

mkdir -p "$MODELS_DIR"
mkdir -p "$TOKENIZER_DIR"
mkdir -p "$CHECKPOINTS_DIR"
mkdir -p "$FINAL_MODEL_DIR"
mkdir -p "$LOGS_DIR"

log_info "Folder structure:"
log_info "  $MODELS_DIR/"
log_info "  ├── tokenizer/     ← BPE tokenizer will be saved here"
log_info "  ├── checkpoints/   ← Training checkpoints saved here"
log_info "  └── final/         ← Final model saved here"
log_info "  $LOGS_DIR/"
log_info "  └── train.log      ← nohup training log"

# =============================================================================
# STEP 5 — Configure accelerate (non-interactive for multi-GPU DDP)
# =============================================================================
log_section "Step 5: Configuring accelerate"

ACCELERATE_CONFIG_DIR="$HOME/.cache/huggingface/accelerate"
ACCELERATE_CONFIG_FILE="$ACCELERATE_CONFIG_DIR/default_config.yaml"

mkdir -p "$ACCELERATE_CONFIG_DIR"

if [ "$NUM_GPUS" -ge 2 ]; then
    log_info "Writing accelerate config for $NUM_GPUS GPUs (DDP + bf16)..."
    cat > "$ACCELERATE_CONFIG_FILE" << EOF
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: MULTI_GPU
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: $NUM_GPUS
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
EOF
    log_info "Accelerate config written: $NUM_GPUS GPUs, bf16, DDP"
elif [ "$NUM_GPUS" -eq 1 ]; then
    log_info "Writing accelerate config for 1 GPU (bf16)..."
    cat > "$ACCELERATE_CONFIG_FILE" << EOF
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: 'NO'
downcast_bf16: 'no'
mixed_precision: bf16
num_machines: 1
num_processes: 1
use_cpu: false
EOF
    log_info "Accelerate config written: 1 GPU, bf16"
else
    log_warn "No GPU detected — writing CPU config"
    cat > "$ACCELERATE_CONFIG_FILE" << EOF
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: 'NO'
mixed_precision: 'no'
num_machines: 1
num_processes: 1
use_cpu: true
EOF
fi

# =============================================================================
# STEP 6 — Train tokenizer
# =============================================================================
log_section "Step 6: Training tokenizer"

# Check tokenizer script exists
if [ ! -f "$TOKENIZER_SCRIPT" ]; then
    log_error "Tokenizer script not found: $TOKENIZER_SCRIPT"
    log_error "Please ensure tokenizer.py is at model/tokenizer.py"
    exit 1
fi

# Skip if tokenizer already trained
if [ -f "$TOKENIZER_DIR/tokenizer.json" ]; then
    log_warn "Tokenizer already exists at $TOKENIZER_DIR — skipping training"
    log_warn "Delete $TOKENIZER_DIR to retrain"
else
    log_info "Starting tokenizer training (~10 mins on CPU)..."
    log_info "Logs will print to terminal..."

    python "$TOKENIZER_SCRIPT" \
        --save_dir "$TOKENIZER_DIR" \
        2>&1 | tee "$LOGS_DIR/tokenizer.log"

    # Check it actually succeeded
    if [ ! -f "$TOKENIZER_DIR/tokenizer.json" ]; then
        log_error "Tokenizer training failed — tokenizer.json not found"
        log_error "Check logs above for details"
        exit 1
    fi

    log_info "Tokenizer saved to: $TOKENIZER_DIR"
fi

# =============================================================================
# STEP 7 — Launch training in nohup
# =============================================================================
log_section "Step 7: Launching training job"

# Check train script exists
if [ ! -f "$TRAIN_SCRIPT" ]; then
    log_error "Train script not found: $TRAIN_SCRIPT"
    log_error "Please ensure train.py is at model/train.py"
    exit 1
fi

# Build training args
TRAIN_ARGS=(
    "--tokenizer_path" "$TOKENIZER_DIR"
    "--output_dir"     "$CHECKPOINTS_DIR"
    "--max_train_steps" "100000"
    "--warmup_steps"   "4000"
    "--eval_every_steps" "1000"
    "--save_every_steps" "5000"
    "--tokens_per_batch" "25000"
    "--max_batch_tokens" "4000"
    "--max_seq_len"    "512"
    "--seed"           "42"
)

# Smoke test overrides
if [ "$SMOKE_TEST" = true ]; then
    log_warn "SMOKE TEST MODE — 100 samples, 500 steps"
    TRAIN_ARGS+=(
        "--smoke_test"
        "--max_train_steps" "500"
        "--warmup_steps"    "50"
        "--eval_every_steps" "50"
        "--save_every_steps" "100"
        "--tokens_per_batch" "1024"
        "--max_batch_tokens" "512"
        "--log_every"       "10"
    )
fi

# Kill any existing training job
PIDFILE="$LOGS_DIR/train.pid"
if [ -f "$PIDFILE" ]; then
    OLD_PID=$(cat "$PIDFILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        log_warn "Existing training job found (PID $OLD_PID) — killing it"
        kill "$OLD_PID"
        sleep 2
    fi
    rm -f "$PIDFILE"
fi

# Clear old log
> "$NOHUP_LOG"

log_info "Launching training with nohup..."
log_info "Logs: $NOHUP_LOG"
log_info "Monitor: tail -f $NOHUP_LOG"

# Launch with accelerate
nohup bash -c "
    source '$VENV_DIR/bin/activate'
    cd '$SCRIPT_DIR'
    accelerate launch \
        --config_file '$ACCELERATE_CONFIG_FILE' \
        '$TRAIN_SCRIPT' ${TRAIN_ARGS[*]}
" >> "$NOHUP_LOG" 2>&1 &

TRAIN_PID=$!
echo "$TRAIN_PID" > "$PIDFILE"
log_info "Training job started — PID: $TRAIN_PID"

# Wait a few seconds and confirm process is still alive
sleep 5
if kill -0 "$TRAIN_PID" 2>/dev/null; then
    log_info "Training process is running"
else
    log_error "Training process died immediately — check logs:"
    log_error "  cat $NOHUP_LOG"
    exit 1
fi

# =============================================================================
# Done
# =============================================================================
log_section "Setup complete"

echo ""
log_info "Summary:"
log_info "  Tokenizer:    $TOKENIZER_DIR"
log_info "  Checkpoints:  $CHECKPOINTS_DIR"
log_info "  Final model:  $FINAL_MODEL_DIR"
log_info "  Training PID: $TRAIN_PID  (saved to $PIDFILE)"
echo ""
log_info "Useful commands:"
log_info "  tail -f $NOHUP_LOG                         # live training log"
log_info "  kill \$(cat $PIDFILE)                        # stop training"
log_info "  tensorboard --logdir $CHECKPOINTS_DIR/tensorboard  # metrics"
echo ""
log_warn "Training is running in the background."
log_warn "It will continue even if you close this terminal."
echo ""