#!/usr/bin/env bash
# Point ComfyUI at the H3 model folders via a generated
# extra_model_paths.yaml, then start ComfyUI in the background and the
# RunPod handler in the foreground.
#
# Weight sources, in priority order:
#   1. RunPod Model Cache snapshot for Comfy-Org/MiniMax-H3 (fast local
#      placement, the same source the production cache endpoint uses).
#      Used for diffusion_models / text_encoders / vae when the snapshot
#      carries the FL2VA diffusion model (pi-H3 is FL2VA-only; this is
#      the one deliberate difference from h3-volume-worker v3, which
#      keyed the cache decision on the Ref2VA file).
#   2. The attached volume (mounted at /runpod-volume), layout
#      models/{diffusion_models,text_encoders,vae,loras} with an extra
#      loras/ folder at the volume root. This was v2's only source; it
#      works but cold-start reads of ~35 GB over the network exceed the
#      20-minute job execution timeout, so it is now the fallback.
# LoRAs always come from the volume (both loras locations merged into
# one symlink directory), so LoRA files can be swapped without an image
# rebuild regardless of where the base weights come from.
set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

VOLUME_DIR="/runpod-volume"
DIFFUSION_MODEL="minimax_h3_fl2va_pruned_int8_convrot.safetensors"
CACHE_MODEL_DIR="$VOLUME_DIR/huggingface-cache/hub/models--Comfy-Org--MiniMax-H3"

# --- Resolve the Model Cache snapshot (same logic as the cache worker) ---
SNAPSHOT=""
if [ -f "$CACHE_MODEL_DIR/refs/main" ]; then
  HASH="$(cat "$CACHE_MODEL_DIR/refs/main" | tr -d '[:space:]')"
  if [ -d "$CACHE_MODEL_DIR/snapshots/$HASH" ]; then
    SNAPSHOT="$CACHE_MODEL_DIR/snapshots/$HASH"
  fi
fi
if [ -z "$SNAPSHOT" ] && [ -d "$CACHE_MODEL_DIR/snapshots" ]; then
  SNAPSHOT="$(ls -d "$CACHE_MODEL_DIR"/snapshots/*/ 2>/dev/null | head -n 1)"
  SNAPSHOT="${SNAPSHOT%/}"
fi

MODEL_BASE=""
MODEL_SOURCE=""
if [ -n "$SNAPSHOT" ] && [ -f "$SNAPSHOT/diffusion_models/$DIFFUSION_MODEL" ]; then
  MODEL_BASE="$SNAPSHOT"
  MODEL_SOURCE="Model Cache"
  echo "[start] Using Model Cache snapshot: $SNAPSHOT"
else
  if [ -n "$SNAPSHOT" ]; then
    echo "[start] Cache snapshot found at $SNAPSHOT but $DIFFUSION_MODEL is not in it; falling back to volume models."
  else
    echo "[start] No Model Cache snapshot found under $CACHE_MODEL_DIR; falling back to volume models."
  fi
  # v2 behaviour: the first candidate that actually contains the
  # diffusion model file wins.
  for candidate in "$VOLUME_DIR/models" "$VOLUME_DIR"; do
    if [ -f "$candidate/diffusion_models/$DIFFUSION_MODEL" ]; then
      MODEL_BASE="$candidate"
      MODEL_SOURCE="volume"
      break
    fi
  done
  if [ -n "$MODEL_BASE" ]; then
    echo "[start] Using volume models at $MODEL_BASE"
  fi
fi

if [ -n "$MODEL_BASE" ]; then
  # Merge the LoRA files from both volume locations (models/loras and
  # the volume root's loras/) into one directory of symlinks, so ComfyUI
  # sees all of them through a single loras path.
  LORAS_DIR="/comfyui/volume_loras"
  mkdir -p "$LORAS_DIR"
  lora_count=0
  for src in "$VOLUME_DIR/models/loras" "$VOLUME_DIR/loras"; do
    [ -d "$src" ] || continue
    for f in "$src"/*.safetensors; do
      [ -e "$f" ] || continue
      name=$(basename "$f")
      # First source wins on a name clash; this also dedupes the case
      # where both entries are the same directory (root-level layout).
      if [ -e "$LORAS_DIR/$name" ]; then
        continue
      fi
      ln -s "$f" "$LORAS_DIR/$name"
      lora_count=$((lora_count + 1))
      echo "[start] LoRA linked: $name"
    done
  done
  echo "[start] Linked $lora_count LoRA file(s) into $LORAS_DIR"
  # pi-H3 adapters must be on the volume (not baked into the image).
  # Warn loudly here; the handler also hard-checks before generating.
  for adapter in pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
                 pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors; do
    if [ -e "$LORAS_DIR/$adapter" ]; then
      echo "[start] pi-H3 adapter present: $adapter ($(stat -c%s "$LORAS_DIR/$adapter") bytes)"
    else
      echo "[start] WARNING: pi-H3 adapter MISSING from volume loras: $adapter"
    fi
  done
  echo "[start] Base weights source: $MODEL_SOURCE ($MODEL_BASE)"

  cat > /comfyui/extra_model_paths.yaml <<EOF
h3models:
    diffusion_models: $MODEL_BASE/diffusion_models
    text_encoders: $MODEL_BASE/text_encoders
    vae: $MODEL_BASE/vae
    loras: $LORAS_DIR
EOF
else
  echo "[start] WARNING: H3 diffusion model ($DIFFUSION_MODEL) not found in cache or under $VOLUME_DIR"
  echo "[start] Volume listing, depth 2 (for debugging):"
  if [ -d "$VOLUME_DIR" ]; then
    find "$VOLUME_DIR" -maxdepth 2 | sort
  else
    echo "[start] (no volume dir)"
  fi
  echo "[start] Cache hub listing (for debugging):"
  ls -la "$VOLUME_DIR/huggingface-cache/hub/" 2>/dev/null || echo "[start] (no cache hub dir)"
  # Continue anyway: jobs will fail with model-not-found, which surfaces
  # the problem per-job instead of crash-looping the worker.
fi

cd /comfyui
python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch &

cd /app
exec python -u handler.py
