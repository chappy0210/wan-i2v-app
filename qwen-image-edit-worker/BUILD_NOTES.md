# Qwen Image Edit Worker — Build Notes (Phase A: code only)

## v2 — MCNL NSFW LoRA baked (2026-12-04, user's go)

- New baked layer: `qwen-image-edit-plus-nsfw-lora.safetensors`
  (ScottzillaSystems, "MCNL v1", OpenRAIL++; 590,058,864 bytes,
  SHA-256 16c48410…d86bb, pinned in the Dockerfile). Chosen by the
  2026-12-04 survey (`~/workspace/research_notes/qwen-image-edit-2511-nsfw-lora-20261203-1529/report.md`):
  the only candidate whose HF metadata names Qwen-Image-Edit-2511
  as base. Plan: `V2_MCNL_PLAN.md` in this directory.
- Handler input `mcnl_strength` (float 0–2, default 0 = bypassed,
  v1 behaviour unchanged). Stock mode only; lightning + MCNL is
  rejected with an explicit error (interaction untested in v2).
- New workflow `qwen_image_edit_stock_mcnl.json`: stock graph +
  node 4 `LoraLoaderModelOnly` (MCNL) between CFGNorm (3) and
  KSampler (12); the handler patches `strength_model` per job.
  `check_models_available` fails fast naming the file when
  mcnl_strength > 0 and the LoRA is not visible.
- Local validation 2026-12-04: py_compile OK; validate/load/patch
  unit checks OK (defaults, range, lightning rejection, strength
  patch, link integrity of the new workflow JSON).

Status: **code and docs only.** Nothing has been uploaded to GitHub, no
image has been built, no endpoint exists, and no RunPod job has run.
Phase A was written and checked locally (handler `py_compile`, both
workflow JSONs parsed, `bash -n` on start.sh — see Validation below).

## What this worker is

A RunPod Serverless worker that edits one image with
**Qwen-Image-Edit-2511** in ComfyUI: the app sends
`{"image": "<base64>", "prompt": "<edit instruction>"}` and gets back
the edited PNG (`image_base64`, `filename`, `seed`, `timing_sec`).
Its job in the product is **creating starting stills for the H3 video
side** (the image-edit tab the user decided on 2026-12-03: Qwen line
over MiniMax-H3-Image, for the lighter footprint and the LoRA
ecosystem).

Two quality modes, mirroring the video side's stock/Turbo split:

- `stock` (default): 40 steps, cfg 4.0 — the real take.
- `lightning`: 4 steps, cfg 1.0 with the LightX2V Lightning LoRA —
  the cheap rehearsal.

An optional second reference image (`image2`) is wired as `image2`
into both text-encode nodes, unscaled, mirroring the official
template; only the primary image is scaled (FluxKontextImageScale)
and VAE-encoded as the edit latent.

The handler reuses the H3 cache worker's (h3-worker-v14) ComfyUI
scaffolding wholesale — `/upload/image`, `/prompt`, `/history`
polling, `/view` fallback download, queue/device diagnostics in
errors, timing fields — **including its safety-guard keyword block,
copied verbatim** (minor / non-consent / real-person terms, EN + JA).

## Where the weights live (the H3 pattern, applied to Qwen)

| Component | Source | Size |
|---|---|---|
| DiT `qwen_image_edit_2511_fp8mixed.safetensors` | **Model Cache**: endpoint Model field = `Comfy-Org/Qwen-Image-Edit`, read from the snapshot's `split_files/diffusion_models/` | 20.53 GB |
| Text encoder `qwen_2.5_vl_7b_fp8_scaled.safetensors` | **Baked into the image** (from `Comfy-Org/Qwen-Image` split files) | 9,384,670,680 B |
| VAE `qwen_image_vae.safetensors` | **Baked into the image** (same repo) | 253,806,246 B |
| Lightning LoRA `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` | **Baked into the image** (lightx2v) | 849,608,296 B |

Each baked file's byte size and SHA-256 are pinned in the Dockerfile;
the build fails on mismatch (same pattern as the H3 LoRA layers).

`start.sh` sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`,
resolves the cache snapshot (`refs/main` first, else the first
snapshot dir — same as h3-worker-v14), and writes
`/comfyui/extra_model_paths.yaml` registering:

- the snapshot's `split_files/diffusion_models` (only when found),
- `/app/baked_models/text_encoders`, `/app/baked_models/vae`,
  `/app/baked_models/loras` (always).

If the fp8mixed DiT is absent from the snapshot, start.sh logs a loud
warning naming the file, and the handler's pre-flight check
(`check_models_available`, via ComfyUI `/object_info`) fails the job
with an error naming it — the same self-diagnosing failure shape as
the H3 worker. Whether RunPod's cached copy of
`Comfy-Org/Qwen-Image-Edit` actually carries the fp8mixed file under
`split_files/` is the open question the first endpoint test answers
(exactly like the FL2VA file question in the H3 worker's v5).

VRAM: DiT 20.5 GB (fp8) + encoder 9.4 GB (fp8) staged by ComfyUI at
~1 MP working resolution fits the 32 GB Pro tier; that is why this
endpoint is specced at 32 GB, not 24 GB.

## Workflows and verified node signatures

Both workflow JSONs implement the official ComfyUI template
`image_qwen_image_edit_2511` graph in API format. The template's
`FluxKontextMultiReferenceLatentMethod` nodes are omitted — the
template's own note says they are not needed with Comfy-Org files.

Chain: `UNETLoader` → `ModelSamplingAuraFlow` (shift 3.1) →
`CFGNorm` (strength 1.0) → [`LoraLoaderModelOnly` Lightning @ 1.0,
lightning file only] → `KSampler` (euler / simple, denoise 1.0;
stock 40 steps cfg 4.0, lightning 4 steps cfg 1.0).
`LoadImage` → `FluxKontextImageScale` feeds **both**
`TextEncodeQwenImageEditPlus` nodes as `image1` **and** `VAEEncode`
as pixels; the positive encode gets the job prompt, the negative
encode gets `""`. `VAEDecode` → `SaveImage` (prefix `qwen_edit`,
patched per job to a unique prefix).

Node signatures verified 2026-12-03 against the **ComfyUI v0.44.0**
source on GitHub (raw.githubusercontent.com/comfyanonymous/ComfyUI,
tag `v0.44.0` — the version the Dockerfile pins):

| Node | Source file | Verified signature |
|---|---|---|
| `TextEncodeQwenImageEditPlus` | `comfy_extras/nodes_qwen.py` | Inputs in order: `clip`, `prompt`, `vae` (optional), `image1` (optional), `image2` (optional), `image3` (optional); output CONDITIONING. The workflows wire clip/prompt/vae/image1 (handler adds image2). |
| `CFGNorm` | `comfy_extras/nodes_cfg.py` | Required: `model`, `strength` (float, default 1.0). **It also takes an optional boolean `pre_cfg` (default false)** — the workflows set it explicitly to `false` (post-CFG behavior, the template default). |
| `FluxKontextImageScale` | `comfy_extras/nodes_flux.py` | Single input `image`, single IMAGE output; snaps to the preferred Kontext resolutions (~1 MP). |
| `ModelSamplingAuraFlow` | `comfy_extras/nodes_model_advanced.py` | Required: `model`, `shift` (float, node default 1.73; template/workflow uses 3.1). An optional advanced `sampling` input exists (default `"flow"`) and is omitted. |
| `CLIPLoader` | `nodes.py` | Inputs `clip_name`, `type`, optional `device`; the type list **includes `"qwen_image"`** in v0.44.0. Workflows use `type: "qwen_image"`, `device: "default"`. |
| `LoraLoaderModelOnly` | `nodes.py` | Required: `model`, `lora_name`, `strength_model`. |
| `UNETLoader` / `VAELoader` / `VAEEncode` / `VAEDecode` / `KSampler` / `LoadImage` / `SaveImage` | `nodes.py` | Standard signatures (`unet_name` + `weight_dtype: "default"`; `vae_name`; KSampler seed/steps/cfg/sampler_name/scheduler/denoise as in the template). |

## Endpoint settings to use at creation time (later phase)

| Setting | Value |
|---|---|
| Container image | `ghcr.io/chappy0210/qwen-image-edit-worker:v1` |
| **Model** | `Comfy-Org/Qwen-Image-Edit` |
| GPU tier | 32 GB Pro ($1.89/hr) |
| Workers | Min 0 / Max 1 |
| Idle timeout | 5 s |
| Execution timeout | 600 s |
| Container disk | 40 GB |
| Network Volume | none (Model Cache supplies the DiT; the rest is baked) |

Container disk note: the image itself carries ~10.5 GB of baked
models on top of the CUDA base + ComfyUI; 40 GB matches the H3 cache
endpoint and leaves room for runtime scratch.

## Expected per-call cost (estimate, not a measurement)

At the 32 GB Pro rate of **$1.89/hr** ($0.000525/s):

- Lightning job: model staging + 4 steps ≈ 20–40 s billed ≈
  **$0.011–0.021 ≈ ¥2–3**.
- Stock job: 40 steps ≈ 60–120 s billed ≈ **$0.032–0.063 ≈ ¥5–10**.
- Queue time before a worker starts is **not billed**.

The phase-C endpoint test will produce the first real numbers;
cross-check timing and the GPU tier in the Billing Explorer before
quoting any cost as firm.

## Files

| File | Role |
|---|---|
| `handler.py` | RunPod handler: image (+ optional image2) + prompt → edited PNG; H3-worker ComfyUI scaffolding and safety guard |
| `start.sh` | Offline env + cache snapshot resolution → `extra_model_paths.yaml` (cache DiT + baked folders); starts ComfyUI, then the handler |
| `requirements.txt` | runpod, requests (torch etc. from the base image / ComfyUI) |
| `Dockerfile` | Same base image and ComfyUI pin (v0.44.0) as the H3 worker; three baked-model layers with size + SHA-256 pins |
| `workflow/qwen_image_edit_stock.json` | Template graph, 40 steps / cfg 4.0, no LoRA |
| `workflow/qwen_image_edit_lightning.json` | Same graph + Lightning LoRA node, 4 steps / cfg 1.0 |
| `build-qwen-image-edit-worker.yml` | GitHub Actions: builds/pushes `ghcr.io/chappy0210/qwen-image-edit-worker:v1` |

## Validation (Phase A, local)

- `python3 -m py_compile handler.py` — pass.
- `json.load` on both workflow files — pass.
- `bash -n start.sh` — pass.

## What remains (later phases, in order)

1. **GitHub upload via browser** (this VM has no git credentials —
   same constraint as the other workers): put
   `qwen-image-edit-worker/` in the `chappy0210/wan-i2v-app` repo and
   copy `build-qwen-image-edit-worker.yml` to
   `.github/workflows/build-qwen-image-edit-worker.yml`; confirm the
   Actions run publishes `ghcr.io/chappy0210/qwen-image-edit-worker:v1`.
   Do NOT submit a test job until the endpoint's image rollout has
   completed and no worker on an old image is alive (standing rule).
2. **Endpoint creation via the RunPod console** with the settings
   table above (Model field = `Comfy-Org/Qwen-Image-Edit`).
3. **Smoke test** with the standard sample
   `~/workspace/wan-i2v-app/h3/test_input_largebust.png` (640×960;
   AI-generated fictional adult woman, long black hair, light
   freckles, large bust, royal-blue halter bikini top, plain white
   wall — visually verified 2026-11-24) and an obvious edit
   instruction, e.g. `"Change her royal-blue halter bikini top to a
   red dress"` — the result must show the red dress with the woman,
   background and framing unchanged. Run it in both modes (stock and
   lightning) and record execution time + cost from the job result
   (billed vs unbilled parts stated separately). If the job errors
   naming `qwen_image_edit_2511_fp8mixed.safetensors`, the Model
   Cache copy of the repo lacks the fp8mixed split file — that is
   the known open question, not a code bug.
4. **Space app tab**: an image-edit tab in the Space app (experiments
   live in the Space first; the native app mirrors settled features
   later) that sends the stored reference image + instruction to
   this endpoint and shows/saves the returned still device-side,
   ready to feed the video side as a starting frame.
