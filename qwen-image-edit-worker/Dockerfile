# Qwen-Image-Edit-2511 — RunPod Serverless worker (Model Cache version, v2)
# v2 (2026-12-04): adds the baked MCNL NSFW LoRA (stock workflow only,
# behind the handler's mcnl_strength input, default off). Everything
# else is unchanged from v1.
#
# Image editing (start-still creation for the H3 video app) with
# Qwen-Image-Edit-2511 in ComfyUI, following the exact pattern of the
# proven H3 cache worker (h3-worker-v14) and the Qwen caption worker:
#
#   * The diffusion model (DiT) is NOT baked into this image and NOT
#     on a Network Volume. The endpoint's "Model" field points at the
#     Hugging Face repo Comfy-Org/Qwen-Image-Edit; RunPod pre-downloads
#     it to worker hosts outside billed time (Model Cache), and
#     start.sh points ComfyUI at the cached snapshot's
#     split_files/diffusion_models/ folder, which carries
#     qwen_image_edit_2511_fp8mixed.safetensors (20.53 GB).
#   * The text encoder, VAE and the Lightning 4-step LoRA are baked
#     into the image at build time (layers below), because the
#     workflow loads them as standalone ComfyUI files from the
#     Comfy-Org/Qwen-Image split layout and the lightx2v repo — not
#     from the Qwen-Image-Edit cache repo. Byte sizes and SHA-256 are
#     pinned; the build fails if a download matches neither.
#
# ComfyUI is pinned to tag v0.44.0 — the same version the H3 worker
# and the Pod benchmarks were proven on. Do not unpin casually:
# tracking master silently changed the ComfyUI version per build and
# later masters hung inside H3 generation.
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    COMFY_HOST=127.0.0.1 \
    COMFY_PORT=8188 \
    WORKFLOW_STOCK=/app/workflow/qwen_image_edit_stock.json \
    WORKFLOW_LIGHTNING=/app/workflow/qwen_image_edit_lightning.json \
    WORKFLOW_STOCK_MCNL=/app/workflow/qwen_image_edit_stock_mcnl.json \
    COMFY_OUTPUT_DIR=/comfyui/output

WORKDIR /app

# --- ComfyUI -------------------------------------------------------------
ARG COMFYUI_REF=v0.44.0
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /comfyui \
    && cd /comfyui && git checkout ${COMFYUI_REF} \
    && pip install --no-cache-dir -r requirements.txt

# --- Worker dependencies ---------------------------------------------------
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# --- Baked-in text encoder: Qwen2.5-VL-7B fp8 scaled -----------------------
# From Comfy-Org/Qwen-Image (the split-files repo the official Qwen
# templates use). Downloaded ONCE here, at image build time (runtime
# stays fully offline: start.sh sets HF_HUB_OFFLINE=1), into
# /app/baked_models/text_encoders; start.sh registers that folder as
# an extra text_encoders search path.
ARG TEXT_ENCODER_URL=https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
ARG TEXT_ENCODER_SHA256=cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4
RUN mkdir -p /app/baked_models/text_encoders \
    && (curl -fL --retry 3 -o /app/baked_models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors "${TEXT_ENCODER_URL}" \
        || wget -q -O /app/baked_models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors "${TEXT_ENCODER_URL}") \
    && test "$(stat -c%s /app/baked_models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors)" = "9384670680" \
    && echo "${TEXT_ENCODER_SHA256}  /app/baked_models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors" | sha256sum -c -

# --- Baked-in VAE: Qwen Image VAE ------------------------------------------
ARG VAE_URL=https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/vae/qwen_image_vae.safetensors
ARG VAE_SHA256=a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f
RUN mkdir -p /app/baked_models/vae \
    && (curl -fL --retry 3 -o /app/baked_models/vae/qwen_image_vae.safetensors "${VAE_URL}" \
        || wget -q -O /app/baked_models/vae/qwen_image_vae.safetensors "${VAE_URL}") \
    && test "$(stat -c%s /app/baked_models/vae/qwen_image_vae.safetensors)" = "253806246" \
    && echo "${VAE_SHA256}  /app/baked_models/vae/qwen_image_vae.safetensors" | sha256sum -c -

# --- Baked-in LoRA: Qwen-Image-Edit-2511 Lightning 4-step (LightX2V) -------
# Used only by the "lightning" workflow (4 steps, cfg 1.0); the stock
# workflow never references it. Same author/family as the H3 Turbo
# LoRA the video worker uses.
ARG LIGHTNING_LORA_URL=https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors
ARG LIGHTNING_LORA_SHA256=22226e8d05d354bb356627d428809f5afd7819399b077238a2b70a82883a904f
RUN mkdir -p /app/baked_models/loras \
    && (curl -fL --retry 3 -o /app/baked_models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors "${LIGHTNING_LORA_URL}" \
        || wget -q -O /app/baked_models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors "${LIGHTNING_LORA_URL}") \
    && test "$(stat -c%s /app/baked_models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors)" = "849608296" \
    && echo "${LIGHTNING_LORA_SHA256}  /app/baked_models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors" | sha256sum -c -

# --- Baked-in LoRA: MCNL NSFW LoRA for Qwen-Image-Edit-2511 (v2) ----------
# ScottzillaSystems/qwen-image-edit-plus-nsfw-lora ("MCNL v1",
# OpenRAIL++). The only surveyed candidate whose HF metadata names
# Qwen/Qwen-Image-Edit-2511 as its base model. Used only by the
# stock_mcnl workflow, behind the handler's mcnl_strength input
# (default 0 = bypassed). Size + SHA-256 pinned from the HF API
# (2026-12-04), same pattern as the other baked layers.
ARG MCNL_LORA_URL=https://huggingface.co/ScottzillaSystems/qwen-image-edit-plus-nsfw-lora/resolve/main/qwen-image-edit-plus-nsfw-lora.safetensors
ARG MCNL_LORA_SHA256=16c4841028615bb82c38e79756c0abad42494d85bca0daebc2939384a74d86bb
RUN (curl -fL --retry 3 -o /app/baked_models/loras/qwen-image-edit-plus-nsfw-lora.safetensors "${MCNL_LORA_URL}" \
        || wget -q -O /app/baked_models/loras/qwen-image-edit-plus-nsfw-lora.safetensors "${MCNL_LORA_URL}") \
    && test "$(stat -c%s /app/baked_models/loras/qwen-image-edit-plus-nsfw-lora.safetensors)" = "590058864" \
    && echo "${MCNL_LORA_SHA256}  /app/baked_models/loras/qwen-image-edit-plus-nsfw-lora.safetensors" | sha256sum -c -

# --- Worker code -----------------------------------------------------------
COPY handler.py /app/handler.py
COPY workflow/ /app/workflow/
COPY start.sh /app/start.sh
RUN chmod +x /app/start.sh

EXPOSE 8188

CMD ["/app/start.sh"]
