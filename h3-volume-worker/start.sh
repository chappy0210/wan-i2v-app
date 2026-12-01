#!/usr/bin/env bash
# Point ComfyUI at the model folders on the attached volume (mounted at
# /runpod-volume on RunPod Serverless) via a generated
# extra_model_paths.yaml, then start ComfyUI in the background and the
# RunPod handler in the foreground.
#
# Layout note: the weights live under models/{diffusion_models,
# text_encoders,vae,loras} (the benchmark-era layout), while the volume
# root also carries a loras/ folder with the Unlocked/Nudification LoRAs.
# The v1 script only accepted root-level folders, so it never wrote the
# yaml and every job failed with model-not-found. v2 detects the real
# base by looking for the diffusion model file itself, and merges both
# loras locations into one symlink directory for ComfyUI.
set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

VOLUME_DIR="/runpod-volume"
DIFFUSION_MODEL="minimax_h3_ref2va_pruned_int8_convrot.safetensors"

# Detect the model base: the first candidate that actually contains the
# diffusion model file wins.
MODEL_BASE=""
for candidate in "$VOLUME_DIR/models" "$VOLUME_DIR"; do
  if [ -f "$candidate/diffusion_models/$DIFFUSION_MODEL" ]; then
    MODEL_BASE="$candidate"
    break
  fi
done

if [ -n "$MODEL_BASE" ]; then
  echo "[start] Using volume models at $MODEL_BASE"

  # Merge the LoRA files from both locations (the base's loras/ and the
  # volume root's loras/) into one directory of symlinks, so ComfyUI
  # sees all of them through a single loras path.
  LORAS_DIR="/comfyui/volume_loras"
  mkdir -p "$LORAS_DIR"
  lora_count=0
  for src in "$MODEL_BASE/loras" "$VOLUME_DIR/loras"; do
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

  cat > /comfyui/extra_model_paths.yaml <<EOF
h3volume:
    diffusion_models: $MODEL_BASE/diffusion_models
    text_encoders: $MODEL_BASE/text_encoders
    vae: $MODEL_BASE/vae
    loras: $LORAS_DIR
EOF
else
  echo "[start] WARNING: H3 diffusion model ($DIFFUSION_MODEL) not found under $VOLUME_DIR"
  echo "[start] Volume listing, depth 2 (for debugging):"
  if [ -d "$VOLUME_DIR" ]; then
    find "$VOLUME_DIR" -maxdepth 2 | sort
  else
    echo "[start] (no volume dir)"
  fi
  # Continue anyway: jobs will fail with model-not-found, which surfaces
  # the problem per-job instead of crash-looping the worker.
fi

cd /comfyui
python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch &

cd /app
exec python -u handler.py
