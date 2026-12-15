# MiniMax H3 pi-H3 1.5 (FL2VA, DWD) — RunPod Serverless TESTBED worker
#
# v5-pih3-sol (ceiling test): 2-step + official built-in Sol-Attn
# (BlockSparseAttention) + PyTorch cu130, to measure the best-case
# cost against Turbo (~¥6). Dense attention remains available via
# the handler's "attention": "dense" input (the v4 workflow file is
# kept), and the v4-pih3 image tag still exists for full rollback.
#
# Testbed only (endpoint minimax-h3 / ega7ma7e6bswnh). Production
# (minimax-h3-cache, worker v14, ComfyUI v0.44.0 pinned) must NOT use
# this image. See BUILD_RUN.md and the plan:
#   goals/runpod-wan-video-generation-app/agent_notes/pi-h3-testbed-plan.md
#
# Base weights come from the RunPod Model Cache snapshot for
# Comfy-Org/MiniMax-H3 (fallback: Global Volume models/), exactly like
# h3-volume-worker v3. The pi-H3 DWD adapters and the Unlocked LoRA are
# NOT baked in (adapter licence is the MiniMax H3 Community License;
# this is a public GHCR image) — they are read from the Global Volume's
# loras/ folders via start.sh's symlink merge.
#
# Base image note: runpod/pytorch has no CUDA 13 tag (newest checked
# 2026-12-15: 3.1.0-cu1290-torch291-ubuntu2404), so the proven v4 base
# is kept and PyTorch is replaced with the cu130 wheels below.
# comfy-kitchen's CUDA kernels (incl. sol_attn) require CUDA Runtime
# 13.0+, and the host driver must be R580+ for CUDA 13.
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    COMFY_HOST=127.0.0.1 \
    COMFY_PORT=8188 \
    WORKFLOW_PIH3=/app/workflow/minimax_h3_pih3_api.json \
    WORKFLOW_PIH3_SOL=/app/workflow/minimax_h3_pih3_sol_api.json \
    COMFY_OUTPUT_DIR=/comfyui/output \
    MAX_WAIT_SEC=300

WORKDIR /app

# --- PyTorch cu130 (ceiling test) ------------------------------------------
# Pinned trio from the official PyTorch index (2.9.1 is the version
# ComfyUI's system requirements recommend with CUDA 13.0). Installed
# before ComfyUI's requirements so nothing downgrades it silently;
# the assert after all installs fails the build if it did.
ARG TORCH_VERSION=2.9.1
ARG TORCHVISION_VERSION=0.24.1
ARG TORCHAUDIO_VERSION=2.9.1
RUN pip install --no-cache-dir \
        torch==${TORCH_VERSION} \
        torchvision==${TORCHVISION_VERSION} \
        torchaudio==${TORCHAUDIO_VERSION} \
        --index-url https://download.pytorch.org/whl/cu130

# --- ComfyUI -------------------------------------------------------------
# ComfyUI-piFlow requires ComfyUI >= 0.45.0. Pinned to v0.45.0 exactly
# (the minimum): production stays on v0.44.0, and a secondary report
# says 0.46 can produce noise-only video, so do not float this pin.
# This is a deliberate, testbed-only exception to the v0.44.0 rule.
ARG COMFYUI_REF=v0.45.0
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /comfyui \
    && cd /comfyui && git checkout ${COMFYUI_REF} \
    && pip install --no-cache-dir -r requirements.txt

# --- ComfyUI-piFlow (pi-H3 nodes) ----------------------------------------
# No tags/releases upstream, so pin the exact commit verified against
# the pi-H3 1.5 workflows (v1.4.3, 2026-12-02). The pack has no extra
# pip requirements (pure ComfyUI-native; verified by code read in the
# plan's research). Apache-2.0.
ARG COMFYUI_PIFLOW_COMMIT=9aa641cd0cdf6df89dea5b6fc89899c5b35f8d7a
RUN git clone https://github.com/Lakonik/ComfyUI-piFlow.git \
        /comfyui/custom_nodes/ComfyUI-piFlow \
    && cd /comfyui/custom_nodes/ComfyUI-piFlow \
    && git checkout ${COMFYUI_PIFLOW_COMMIT}

# --- Worker dependencies ---------------------------------------------------
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Fail the build (not the billed test run) if anything above replaced
# the cu130 PyTorch with another CUDA build.
RUN python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); assert torch.version.cuda and torch.version.cuda.startswith('13.'), 'PyTorch is not a CUDA 13 build'"

# --- Worker code -----------------------------------------------------------
COPY handler.py /app/handler.py
COPY workflow/ /app/workflow/
COPY start.sh /app/start.sh
RUN chmod +x /app/start.sh

EXPOSE 8188

CMD ["/app/start.sh"]
