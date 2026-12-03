#!/usr/bin/env bash
# Resolve the RunPod Model Cache snapshot for Comfy-Org/Qwen-Image-Edit
# and generate ComfyUI's extra_model_paths.yaml, then start ComfyUI in
# the background and the RunPod handler in the foreground.
#
# Model layout:
#   * DiT (qwen_image_edit_2511_fp8mixed.safetensors) comes from the
#     Model Cache snapshot, under split_files/diffusion_models/.
#   * Text encoder, VAE and the Lightning LoRA are baked into the
#     image at build time (see the Dockerfile) under
#     /app/baked_models/{text_encoders,vae,loras}/ and are registered
#     unconditionally — they do not depend on the cache being present.
set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CACHE_MODEL_DIR="/runpod-volume/huggingface-cache/hub/models--Comfy-Org--Qwen-Image-Edit"
DIT_FILE="qwen_image_edit_2511_fp8mixed.safetensors"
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

# The baked folders are always registered; the cache section is added
# only when the snapshot (with the split_files layout) is found.
{
  echo "baked:"
  echo "    text_encoders: /app/baked_models/text_encoders"
  echo "    vae: /app/baked_models/vae"
  echo "    loras: /app/baked_models/loras"
} > /comfyui/extra_model_paths.yaml

if [ -n "$SNAPSHOT" ] && [ -d "$SNAPSHOT/split_files/diffusion_models" ]; then
  echo "[start] Using cached Qwen-Image-Edit snapshot: $SNAPSHOT"
  cat >> /comfyui/extra_model_paths.yaml <<EOF
qwen_image_edit_cache:
    diffusion_models: $SNAPSHOT/split_files/diffusion_models
EOF
  # Whether RunPod's cached copy of Comfy-Org/Qwen-Image-Edit actually
  # carries the fp8mixed 2511 DiT is the open question the first
  # endpoint test answers; name the file loudly here (and the handler
  # names it again in the job error) if absent.
  if [ -f "$SNAPSHOT/split_files/diffusion_models/$DIT_FILE" ]; then
    echo "[start] fp8mixed DiT present in cache snapshot."
  else
    echo "[start] WARNING: $DIT_FILE NOT found in the cache snapshot at $SNAPSHOT/split_files/diffusion_models;"
    echo "[start] every job will fail with an error naming that file."
    ls -la "$SNAPSHOT/split_files/diffusion_models" 2>/dev/null || echo "[start] (no split_files/diffusion_models dir)"
  fi
else
  echo "[start] WARNING: Qwen-Image-Edit cache snapshot not found under $CACHE_MODEL_DIR"
  echo "[start] Cache root listing (for debugging):"
  ls -la /runpod-volume/huggingface-cache/hub/ 2>/dev/null || echo "[start] (no cache hub dir)"
  ls -la "$CACHE_MODEL_DIR" 2>/dev/null || echo "[start] (no model cache dir)"
  # Continue anyway: jobs will fail with model-not-found, which surfaces
  # the problem per-job instead of crash-looping the worker.
fi

for f in \
  /app/baked_models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors \
  /app/baked_models/vae/qwen_image_vae.safetensors \
  /app/baked_models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors
do
  if [ -f "$f" ]; then
    echo "[start] Baked model present: $f"
  else
    echo "[start] WARNING: baked model missing at $f; jobs needing it will fail."
  fi
done

cd /comfyui
python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch &

cd /app
exec python -u handler.py
