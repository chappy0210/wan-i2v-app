#!/usr/bin/env bash
# v15 candidate: v14 start.sh plus presence checks for the baked
# pi-H3 adapters and the ComfyUI-piFlow custom node pack.
# Resolve the RunPod Model Cache snapshot for Comfy-Org/MiniMax-H3 and
# generate ComfyUI's extra_model_paths.yaml pointing at it, then start
# ComfyUI in the background and the RunPod handler in the foreground.
# The yaml also registers /app/baked_loras (LoRA and pi-H3 adapter
# files baked into the image at build time, see the Dockerfile) as an
# extra loras folder. No Network/Global Volume is consulted: base
# weights come from the Model Cache only, so this worker runs the
# same on the volume-less production endpoint and on the testbed
# (which has a volume attached but must not be depended on).
set -e

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

CACHE_MODEL_DIR="/runpod-volume/huggingface-cache/hub/models--Comfy-Org--MiniMax-H3"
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

if [ -n "$SNAPSHOT" ] && [ -d "$SNAPSHOT/diffusion_models" ]; then
  echo "[start] Using cached H3 snapshot: $SNAPSHOT"
  cat > /comfyui/extra_model_paths.yaml <<EOF
h3cache:
    diffusion_models: $SNAPSHOT/diffusion_models
    text_encoders: $SNAPSHOT/text_encoders
    vae: $SNAPSHOT/vae
    loras: $SNAPSHOT/loras
baked:
    loras: /app/baked_loras
EOF
  # Name missing files loudly here (and the handler names them again
  # in the job error) instead of failing obscurely mid-generation.
  if [ -f "$SNAPSHOT/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors" ]; then
    echo "[start] FL2VA weights present in cache snapshot."
  else
    echo "[start] WARNING: minimax_h3_fl2va_pruned_int8_convrot.safetensors NOT found in the cache snapshot;"
    echo "[start] model_variant=fl2va jobs will fail with an error naming that file."
  fi
  if [ -f /app/baked_loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors ]; then
    echo "[start] Baked-in FL2VA Turbo v1.3 LoRA present."
  else
    echo "[start] WARNING: baked-in FL2VA Turbo v1.3 LoRA missing at /app/baked_loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors;"
    echo "[start] fl2va turbo jobs will fail with a LoRA-not-found error."
  fi
else
  echo "[start] WARNING: MiniMax-H3 cache snapshot not found under $CACHE_MODEL_DIR"
  echo "[start] Cache root listing (for debugging):"
  ls -la /runpod-volume/huggingface-cache/hub/ 2>/dev/null || echo "[start] (no cache hub dir)"
  ls -la "$CACHE_MODEL_DIR" 2>/dev/null || echo "[start] (no model cache dir)"
  # Continue anyway: jobs will fail with model-not-found, which surfaces
  # the problem per-job instead of crash-looping the worker.
fi

if [ -f /app/baked_loras/MMH3-I2V-NSFWUnlockedV2-lora.safetensors ]; then
  echo "[start] Baked-in Unlocked LoRA present."
else
  echo "[start] WARNING: baked-in Unlocked LoRA missing at /app/baked_loras/MMH3-I2V-NSFWUnlockedV2-lora.safetensors;"
  echo "[start] jobs with unlocked_strength set will fail; jobs without it are unaffected."
fi

for adapter in pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
               pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors; do
  if [ -f "/app/baked_loras/$adapter" ]; then
    echo "[start] Baked-in pi-H3 adapter present: $adapter ($(stat -c%s "/app/baked_loras/$adapter") bytes)"
  else
    echo "[start] WARNING: baked-in pi-H3 adapter MISSING at /app/baked_loras/$adapter;"
    echo "[start] mode=pih3 jobs using it will fail the handler pre-flight check."
  fi
done

if [ -d /comfyui/custom_nodes/ComfyUI-piFlow ]; then
  echo "[start] ComfyUI-piFlow custom node pack present."
else
  echo "[start] WARNING: ComfyUI-piFlow missing at /comfyui/custom_nodes/ComfyUI-piFlow;"
  echo "[start] mode=pih3 jobs will fail the handler pre-flight check."
fi

cd /comfyui
python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch &

cd /app
exec python -u handler.py
