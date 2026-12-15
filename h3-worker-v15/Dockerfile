# MiniMax H3 — RunPod Serverless worker v15 CANDIDATE (Model Cache)
#
# v15 changes vs v14:
#   * Third mode "pih3": pi-H3 1.5 FL2VA DWD distillation (2/4 steps,
#     Sol-Attn default / dense selectable). Both DWD adapters are
#     baked into the image (layers below, size+SHA-256 pinned).
#     Act LoRAs stack in pih3 mode through the same handler inputs
#     and node ids as FL2VA stock/turbo; mute works in pih3 mode.
#   * ComfyUI v0.44.0 -> v0.45.0 (ComfyUI-piFlow requires >= 0.45.0;
#     deliberate pin change with a regression gate — plan phase 2.
#     Master tracking remains forbidden; 0.46 has a noise-video
#     secondary report, so the pin sits exactly at the minimum).
#   * ComfyUI-piFlow pinned at commit
#     9aa641cd0cdf6df89dea5b6fc89899c5b35f8d7a (v1.4.3).
#   * PyTorch replaced with 2.9.1+cu130 wheels (runpod/pytorch has
#     no CUDA 13 tag; comfy-kitchen's sol_attn kernels need CUDA
#     Runtime 13.0+ and a host driver R580+). Build asserts
#     torch.version.cuda is 13.x after all installs.
#   * License + NOTICE + change notice included under /app/licenses
#     (and /app/NOTICE) for the adapters and every baked LoRA.
#   * Published ONLY to the PRIVATE package
#     ghcr.io/chappy0210/h3-worker-private (tag :v15). The old public
#     packages cannot be made private again, so this image must
#     never be pushed to them. First-push visibility gate: see
#     BUILD_RUN.md — push the weightless :visibility-probe tag and
#     confirm the package is private BEFORE any :v15 push.
#
# Everything else is v14: same base image, same baked LoRA set with
# the same size/SHA pins, same stock/turbo/Ref2VA workflows
# (byte-identical), same handler inputs (mode:"pih3" is additive).
#
# Model weights are NOT baked into this image and NOT on a Network
# Volume. The endpoint's "Model" field points at the Hugging Face repo
# Comfy-Org/MiniMax-H3; RunPod pre-downloads it to worker hosts outside
# billed time (Model Cache), and start.sh points ComfyUI at the cached
# snapshot. No volume is required at runtime (the testbed endpoint has
# one attached; this worker must not depend on it).
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    COMFY_HOST=127.0.0.1 \
    COMFY_PORT=8188 \
    WORKFLOW_STOCK=/app/workflow/minimax_h3_r2v_api_stock.json \
    WORKFLOW_TURBO=/app/workflow/minimax_h3_r2v_api_turbo.json \
    WORKFLOW_FL2VA_STOCK=/app/workflow/minimax_h3_i2v_api_stock.json \
    WORKFLOW_FL2VA_TURBO=/app/workflow/minimax_h3_i2v_api_turbo.json \
    WORKFLOW_PIH3=/app/workflow/minimax_h3_pih3_api.json \
    WORKFLOW_PIH3_SOL=/app/workflow/minimax_h3_pih3_sol_api.json \
    COMFY_OUTPUT_DIR=/comfyui/output

WORKDIR /app

# --- PyTorch cu130 ---------------------------------------------------------
# Pinned trio from the official PyTorch index (2.9.1 is the version
# ComfyUI's system requirements recommend with CUDA 13.0; proven on
# the pi-H3 testbed worker v5, 2026-12-15). Installed before
# ComfyUI's requirements so nothing downgrades it silently; the
# assert after all installs fails the build if it did.
ARG TORCH_VERSION=2.9.1
ARG TORCHVISION_VERSION=0.24.1
ARG TORCHAUDIO_VERSION=2.9.1
RUN pip install --no-cache-dir \
        torch==${TORCH_VERSION} \
        torchvision==${TORCHVISION_VERSION} \
        torchaudio==${TORCHAUDIO_VERSION} \
        --index-url https://download.pytorch.org/whl/cu130

# --- ComfyUI -------------------------------------------------------------
# Pinned to v0.45.0 exactly: ComfyUI-piFlow requires >= 0.45.0, and a
# secondary report says 0.46 can produce noise-only video, so do not
# float this pin. (Production v14 pins v0.44.0 because later masters
# hung inside generation in tests 3-4; this bump is deliberate and
# gated on the phase-2 regression matrix, hang watch included.)
ARG COMFYUI_REF=v0.45.0
RUN git clone https://github.com/comfyanonymous/ComfyUI.git /comfyui \
    && cd /comfyui && git checkout ${COMFYUI_REF} \
    && pip install --no-cache-dir -r requirements.txt

# --- ComfyUI-piFlow (pi-H3 nodes) ----------------------------------------
# No tags/releases upstream, so pin the exact commit verified against
# the pi-H3 1.5 workflows (v1.4.3, 2026-12-02; testbed-proven).
# The pack has no extra pip requirements (pure ComfyUI-native).
# Apache-2.0.
ARG COMFYUI_PIFLOW_COMMIT=9aa641cd0cdf6df89dea5b6fc89899c5b35f8d7a
RUN git clone https://github.com/Lakonik/ComfyUI-piFlow.git \
        /comfyui/custom_nodes/ComfyUI-piFlow \
    && cd /comfyui/custom_nodes/ComfyUI-piFlow \
    && git checkout ${COMFYUI_PIFLOW_COMMIT}

# --- Worker dependencies ---------------------------------------------------
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Fail the build (not a billed run) if anything above replaced the
# cu130 PyTorch with another CUDA build.
RUN python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); assert torch.version.cuda and torch.version.cuda.startswith('13.'), 'PyTorch is not a CUDA 13 build'"

# --- Baked-in LoRA: NSFW Unlocked V2 ---------------------------------------
# Downloaded ONCE here, at image build time (runtime stays fully
# offline: start.sh sets HF_HUB_OFFLINE=1), into /app/baked_loras;
# start.sh registers that folder as an additional loras search path
# next to the cache snapshot's loras folder. Byte size and SHA-256 are
# pinned to the file verified against the Hugging Face API (repo
# iamgroot1212/minimax-h3-loras, checked 2026-11-22); the build fails
# if the download matches neither.
ARG UNLOCKED_LORA_URL=https://huggingface.co/iamgroot1212/minimax-h3-loras/resolve/main/MMH3-I2V-NSFWUnlockedV2-lora.safetensors
ARG UNLOCKED_LORA_SHA256=8138e5ec1c6cc79706f1129311e90dcd04cc0ef708336c494161b09057f34c07
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/MMH3-I2V-NSFWUnlockedV2-lora.safetensors "${UNLOCKED_LORA_URL}" \
        || wget -q -O /app/baked_loras/MMH3-I2V-NSFWUnlockedV2-lora.safetensors "${UNLOCKED_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/MMH3-I2V-NSFWUnlockedV2-lora.safetensors)" = "172065637" \
    && echo "${UNLOCKED_LORA_SHA256}  /app/baked_loras/MMH3-I2V-NSFWUnlockedV2-lora.safetensors" | sha256sum -c -

# --- Baked-in LoRA: FL2VA Turbo 4-step v1.3 (LightX2V) ---------------------
# The Model Cache can only serve files inside Comfy-Org/MiniMax-H3,
# which carries v1.0 of this LoRA; v1.3 is baked in like the Unlocked
# LoRA above, into the same /app/baked_loras folder. Byte size and
# SHA-256 are pinned to the Hugging Face API values (repo
# lightx2v/Minimax-h3-Turbo, checked 2026-11-22); the build fails if
# the download matches neither.
ARG TURBO13_LORA_URL=https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors
ARG TURBO13_LORA_SHA256=70103fd0d80a947ed4e7fe6f88915863d54ef22c5cab03bd5d2fd649385ffe1e
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors "${TURBO13_LORA_URL}" \
        || wget -q -O /app/baked_loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors "${TURBO13_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors)" = "1956193000" \
    && echo "${TURBO13_LORA_SHA256}  /app/baked_loras/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors" | sha256sum -c -


# --- Baked-in LoRA: PenisHelper V2 (v10) -----------------------------------
ARG PENISHELPER_LORA_URL=https://huggingface.co/iamgroot1212/minimax-h3-loras/resolve/main/MMH3-Hybrid-PenisHelperV2-lora.safetensors
ARG PENISHELPER_LORA_SHA256=43218f9f55264306d58e119aa7e133684c20f897fdb60fd5706e8e70783a4bb9
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/MMH3-Hybrid-PenisHelperV2-lora.safetensors "${PENISHELPER_LORA_URL}" \
        || wget -q -O /app/baked_loras/MMH3-Hybrid-PenisHelperV2-lora.safetensors "${PENISHELPER_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/MMH3-Hybrid-PenisHelperV2-lora.safetensors)" = "155131504" \
    && echo "${PENISHELPER_LORA_SHA256}  /app/baked_loras/MMH3-Hybrid-PenisHelperV2-lora.safetensors" | sha256sum -c -

# --- Baked-in LoRA: HMPussy stills "Vagina" (v10, standard LoRA) -----------
ARG VAGINA_LORA_URL=https://huggingface.co/Hearmeman/minimax-h3-loras/resolve/main/Vagina_minimax-h3_epoch20.safetensors
ARG VAGINA_LORA_SHA256=373c3cad3bf27047fdd754fe111443d97e70e3108a8829f2ec63c48832466eb3
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/Vagina_minimax-h3_epoch20.safetensors "${VAGINA_LORA_URL}" \
        || wget -q -O /app/baked_loras/Vagina_minimax-h3_epoch20.safetensors "${VAGINA_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/Vagina_minimax-h3_epoch20.safetensors)" = "77580008" \
    && echo "${VAGINA_LORA_SHA256}  /app/baked_loras/Vagina_minimax-h3_epoch20.safetensors" | sha256sum -c -

# --- Baked-in LoRA: HMPussy video (v10, LoKr adapter) -----------------------
ARG HMPUSSY_LORA_URL=https://huggingface.co/Hearmeman/minimax-h3-loras/resolve/main/hmpussy_v6_epoch30.safetensors
ARG HMPUSSY_LORA_SHA256=3080f4fbcbba4fc06bd09240c7eedb6a5128eb0e19feb001cdf97a7a0941a6ee
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/hmpussy_v6_epoch30.safetensors "${HMPUSSY_LORA_URL}" \
        || wget -q -O /app/baked_loras/hmpussy_v6_epoch30.safetensors "${HMPUSSY_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/hmpussy_v6_epoch30.safetensors)" = "626294968" \
    && echo "${HMPUSSY_LORA_SHA256}  /app/baked_loras/hmpussy_v6_epoch30.safetensors" | sha256sum -c -

# --- Baked-in LoRA: HMPenis V2 (v11, standard LoRA) -------------------------
ARG HMPENIS_LORA_URL=https://huggingface.co/Hearmeman/minimax-h3-loras/resolve/main/HMPenis_v2_e35.safetensors
ARG HMPENIS_LORA_SHA256=c6c58e9fee848b45e99f97d2520aba4ac63dfc354c07e13c29ac5d8a31a68060
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/HMPenis_v2_e35.safetensors "${HMPENIS_LORA_URL}" \
        || wget -q -O /app/baked_loras/HMPenis_v2_e35.safetensors "${HMPENIS_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/HMPenis_v2_e35.safetensors)" = "310168344" \
    && echo "${HMPENIS_LORA_SHA256}  /app/baked_loras/HMPenis_v2_e35.safetensors" | sha256sum -c -

# --- Baked-in LoRA: HMCumshot V2 (v12, LoKr) --------------------------------
ARG CUMSHOT_LORA_URL=https://huggingface.co/Hearmeman/minimax-h3-loras/resolve/main/HMCumshot_V2.safetensors
ARG CUMSHOT_LORA_SHA256=1a5b7948bb97f27737e62c3dd5497a3afb77517f230787f45e45c7d8fe3dc24d
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/HMCumshot_V2.safetensors "${CUMSHOT_LORA_URL}" \
        || wget -q -O /app/baked_loras/HMCumshot_V2.safetensors "${CUMSHOT_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/HMCumshot_V2.safetensors)" = "626294968" \
    && echo "${CUMSHOT_LORA_SHA256}  /app/baked_loras/HMCumshot_V2.safetensors" | sha256sum -c -

# --- Baked-in LoRA: Deepthroat (v14) ---------------------------------------
ARG DEEPTHROAT_LORA_URL=https://huggingface.co/iamgroot1212/minimax-h3-loras/resolve/main/MMH3-I2V-Deepthroat-lora.safetensors
ARG DEEPTHROAT_LORA_SHA256=1fd239662f6290255b0bb3a220764fb53aab2859378f7fd3024030c1e1991cb2
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/MMH3-I2V-Deepthroat-lora.safetensors "${DEEPTHROAT_LORA_URL}" \
        || wget -q -O /app/baked_loras/MMH3-I2V-Deepthroat-lora.safetensors "${DEEPTHROAT_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/MMH3-I2V-Deepthroat-lora.safetensors)" = "298263792" \
    && echo "${DEEPTHROAT_LORA_SHA256}  /app/baked_loras/MMH3-I2V-Deepthroat-lora.safetensors" | sha256sum -c -

# --- Baked-in LoRA: CloseUpBlowjob (v14) -----------------------------------
ARG CLOSEUPBJ_LORA_URL=https://huggingface.co/iamgroot1212/minimax-h3-loras/resolve/main/MMH3-I2V-CloseUpBlowjob-lora.safetensors
ARG CLOSEUPBJ_LORA_SHA256=7095fc8a784a40e33c4ef2bf06d5f6eee105532631326e973c2cb5a89d4874de
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/MMH3-I2V-CloseUpBlowjob-lora.safetensors "${CLOSEUPBJ_LORA_URL}" \
        || wget -q -O /app/baked_loras/MMH3-I2V-CloseUpBlowjob-lora.safetensors "${CLOSEUPBJ_LORA_URL}") \
    && test "$(stat -c%s /app/baked_loras/MMH3-I2V-CloseUpBlowjob-lora.safetensors)" = "310170064" \
    && echo "${CLOSEUPBJ_LORA_SHA256}  /app/baked_loras/MMH3-I2V-CloseUpBlowjob-lora.safetensors" | sha256sum -c -

# --- Baked-in pi-H3 1.5 DWD adapters (v15) ---------------------------------
# Downloaded ONCE here, at image build time (runtime stays fully
# offline: start.sh sets HF_HUB_OFFLINE=1), into /app/baked_loras
# alongside the LoRAs so ComfyUI's loras search path sees them.
# Revision pinned to the commit verified against the HF API on
# 2026-12-15 (repo Lakonik/pi-H3); byte size and SHA-256 pinned to
# the same values the Global Volume copies were verified against.
# The build fails if a download matches neither. These adapters are
# Model Derivatives under the MiniMax H3 Community License — this
# image is published to a private package only, and the license
# text + NOTICE are included under /app/licenses (see BUILD_RUN.md).
ARG PIH3_HF_REVISION=dc5e89e06d898f014f705e6b1108fa5b25f3b396
ARG PIH3_2STEP_URL=https://huggingface.co/Lakonik/pi-H3/resolve/${PIH3_HF_REVISION}/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors
ARG PIH3_2STEP_SHA256=486ec7a69badeafadc12876c6a45321f83dcbfb55775dd4f222e04657a3a9a5c
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors "${PIH3_2STEP_URL}" \
        || wget -q -O /app/baked_loras/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors "${PIH3_2STEP_URL}") \
    && test "$(stat -c%s /app/baked_loras/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors)" = "2192176240" \
    && echo "${PIH3_2STEP_SHA256}  /app/baked_loras/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors" | sha256sum -c -

ARG PIH3_4STEP_URL=https://huggingface.co/Lakonik/pi-H3/resolve/${PIH3_HF_REVISION}/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors
ARG PIH3_4STEP_SHA256=107f17aa1b6e4e228f0fdfd7620090546c6b23fdc6a90d515a33dcfff7b7f3a6
RUN mkdir -p /app/baked_loras \
    && (curl -fL --retry 3 -o /app/baked_loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors "${PIH3_4STEP_URL}" \
        || wget -q -O /app/baked_loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors "${PIH3_4STEP_URL}") \
    && test "$(stat -c%s /app/baked_loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors)" = "2192176240" \
    && echo "${PIH3_4STEP_SHA256}  /app/baked_loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors" | sha256sum -c -

# --- Worker code + licenses ------------------------------------------------
COPY handler.py /app/handler.py
COPY workflow/ /app/workflow/
COPY licenses/ /app/licenses/
COPY licenses/NOTICE /app/NOTICE
COPY start.sh /app/start.sh
RUN chmod +x /app/start.sh

EXPOSE 8188

CMD ["/app/start.sh"]
