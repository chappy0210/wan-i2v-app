"""
RunPod Serverless handler for Qwen-Image-Edit-2511 via ComfyUI, using
RunPod's Model Cache for the diffusion model and image-baked files for
everything else. Modeled on the H3 cache worker (h3-worker-v14).

How it works
------------
The endpoint's "Model" field is set to the Hugging Face repo
``Comfy-Org/Qwen-Image-Edit``. RunPod pre-downloads that repo onto
worker hosts (outside billed time) at:

    /runpod-volume/huggingface-cache/hub/models--Comfy-Org--Qwen-Image-Edit/
        snapshots/<commit-hash>/
            split_files/diffusion_models/
                qwen_image_edit_2511_fp8mixed.safetensors   (the DiT)

start.sh resolves that snapshot directory and generates ComfyUI's
extra_model_paths.yaml so the workflow's UNETLoader finds the DiT by
name. The text encoder, VAE and the Lightning LoRA are NOT in that
repo's split layout the workflow needs, so the Dockerfile bakes them
into the image at build time under /app/baked_models/ and start.sh
registers those folders too. ComfyUI is started separately (see
start.sh) on http://127.0.0.1:8188 . This handler uploads the input
image(s), patches the selected workflow (stock 40-step or Lightning
4-step), queues it, and returns the edited image as base64.

Workflows
---------
Both workflows implement the official ComfyUI template
``image_qwen_image_edit_2511`` graph (the template's
FluxKontextMultiReferenceLatentMethod nodes are omitted — the
template's own note says they are not needed with Comfy-Org files):

  UNETLoader -> ModelSamplingAuraFlow (shift 3.1) -> CFGNorm (1.0)
  -> [lightning only: LoraLoaderModelOnly Lightning-4steps @ 1.0]
  -> KSampler (euler / simple, denoise 1.0)
  LoadImage -> FluxKontextImageScale -> image1 of both
  TextEncodeQwenImageEditPlus nodes AND VAEEncode pixels.
  Positive encode prompt = the job's edit instruction; negative = "".

  "stock"     (default) 40 steps, cfg 4.0, no LoRA.
  "lightning"            4 steps, cfg 1.0, Lightning LoRA applied.

Worker v2 adds the MCNL NSFW LoRA (baked, see Dockerfile) for the
stock workflow only: when "mcnl_strength" > 0 the handler runs
qwen_image_edit_stock_mcnl.json, which inserts a
LoraLoaderModelOnly (MCNL) between CFGNorm and the KSampler.
Absent / 0 = bypassed, so v1 behaviour is unchanged. MCNL +
Lightning is not offered in v2 (interaction untested).

Input (job["input"])
--------------------
{
  "image": "<base64-encoded PNG/JPEG>",   # required, image to edit
  "prompt": "Change her top to red",      # required, edit instruction
  "image2": "<base64>",                   # optional second reference;
                                          #   wired as image2 into both
                                          #   encode nodes, unscaled
  "mode": "stock" | "lightning",          # optional, default "stock"
  "mcnl_strength": 0.8,                   # optional, stock only,
                                          #   default 0 (off), 0..2
  "steps": 40,                            # optional override
  "cfg": 4.0,                             # optional override
  "seed": 42                              # optional, random if omitted
}

Output
------
{"image_base64": "...", "filename": "...", "seed": 42,
 "format": "png", "timing_sec": {"comfy_ready_wait": ..., "generation": ...}}
or {"error": "..."} on failure.
"""

import base64
import copy
import glob
import json
import os
import random
import time
import uuid

import requests

try:
    import runpod
except ImportError:  # Allows local py_compile without runpod installed.
    runpod = None

COMFY_HOST = os.environ.get("COMFY_HOST", "127.0.0.1")
COMFY_PORT = os.environ.get("COMFY_PORT", "8188")
COMFY_BASE = f"http://{COMFY_HOST}:{COMFY_PORT}"
WORKFLOW_STOCK = os.environ.get(
    "WORKFLOW_STOCK", "/app/workflow/qwen_image_edit_stock.json"
)
WORKFLOW_LIGHTNING = os.environ.get(
    "WORKFLOW_LIGHTNING", "/app/workflow/qwen_image_edit_lightning.json"
)
WORKFLOW_STOCK_MCNL = os.environ.get(
    "WORKFLOW_STOCK_MCNL", "/app/workflow/qwen_image_edit_stock_mcnl.json"
)
COMFY_OUTPUT_DIR = os.environ.get("COMFY_OUTPUT_DIR", "/comfyui/output")

MAX_BASE64_IMAGE_MB = int(os.environ.get("MAX_BASE64_IMAGE_MB", "30"))
POLL_INTERVAL_SEC = 5
# The endpoint's execution timeout is 600 s; keep the in-handler wait
# below it so a stuck generation fails with this handler's diagnostic
# error instead of the platform's bare timeout kill.
MAX_WAIT_SEC = int(os.environ.get("MAX_WAIT_SEC", "540"))

# The diffusion weights the Model Cache snapshot must carry. Its
# presence in RunPod's cached copy of Comfy-Org/Qwen-Image-Edit is the
# thing the first endpoint test proves; check_models_available names
# it explicitly when it is missing.
EXPECTED_UNET = "qwen_image_edit_2511_fp8mixed.safetensors"
LIGHTNING_LORA = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
MCNL_LORA = "qwen-image-edit-plus-nsfw-lora.safetensors"

# Workflow node ids (identical layout in both workflow files):
LOAD_IMAGE_NODE = "7"
POS_ENCODE_NODE = "9"
NEG_ENCODE_NODE = "10"
KSAMPLER_NODE = "12"
SAVE_IMAGE_NODE = "14"
IMAGE2_NODE = "15"  # added by patch_workflow only when image2 is given
MCNL_NODE = "4"  # LoraLoaderModelOnly, only in the stock_mcnl workflow


# ---------------------------------------------------------------------------
# Safety guard (same policy as the Wan / H3 workers)
# ---------------------------------------------------------------------------
_BANNED_TERMS = (
    # minors / underage (EN)
    "minor", "underage", "child", "children", "kid", "teen", "teenager",
    "preteen", "loli", "lolita", "shota", "schoolgirl", "schoolboy",
    "young girl", "young boy", "little girl", "little boy",
    # minors / underage (JA)
    "未成年", "児童", "小学生", "中学生", "ロリ", "ショタ", "幼女", "少女を",
    # non-consensual / real-person sexual content (EN)
    "non-consensual", "nonconsensual", "without consent", "real person",
    "celebrity", "deepfake", "face swap", "faceswap",
    # non-consensual / real-person sexual content (JA)
    "実在", "有名人", "芸能人", "無断", "同意なし", "ディープフェイク",
)


def check_prompt_allowed(prompt: str) -> str | None:
    """Return an error message if the prompt is rejected, else None."""
    text = prompt.lower()
    for term in _BANNED_TERMS:
        if term.lower() in text:
            return (
                "Prompt rejected by safety guard: prompts requesting minors / "
                "underage-looking characters or non-consensual real-person "
                "sexual content are not allowed."
            )
    return None


# ---------------------------------------------------------------------------
# ComfyUI helpers
# ---------------------------------------------------------------------------

def wait_for_comfy(timeout_sec: int = 240) -> float:
    """Wait for ComfyUI to answer; return how many seconds it took."""
    started = time.time()
    deadline = started + timeout_sec
    last_problem = "no response yet"
    while time.time() < deadline:
        try:
            r = requests.get(f"{COMFY_BASE}/system_stats", timeout=5)
            if r.status_code == 200:
                return time.time() - started
            last_problem = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last_problem = f"{type(e).__name__}: {e}"
        time.sleep(3)
    raise RuntimeError(
        f"ComfyUI did not become ready in {timeout_sec}s (last problem: {last_problem})"
    )


def _loader_options(node_class: str, input_name: str) -> list:
    r = requests.get(f"{COMFY_BASE}/object_info/{node_class}", timeout=30)
    r.raise_for_status()
    info = r.json()
    return (
        info.get(node_class, {})
        .get("input", {})
        .get("required", {})
        .get(input_name, [[]])[0]
    )


def check_models_available(mode: str, mcnl_strength: float = 0.0) -> None:
    """Fail fast (and informatively) if the weights a mode needs are
    not visible to ComfyUI, instead of hanging inside a generation."""
    try:
        options = _loader_options("UNETLoader", "unet_name")
    except Exception as e:  # noqa: BLE001 - report and let generation try anyway
        print(f"model check skipped: {e}", flush=True)
        return
    if EXPECTED_UNET not in options:
        raise RuntimeError(
            f"Qwen-Image-Edit diffusion model not visible to ComfyUI: "
            f"expected {EXPECTED_UNET!r}, UNETLoader offers: {options}. "
            f"The Model Cache snapshot of Comfy-Org/Qwen-Image-Edit on "
            f"this host does not contain the fp8mixed DiT under "
            f"split_files/diffusion_models/."
        )
    wanted_lora = None
    if mode == "lightning":
        wanted_lora = LIGHTNING_LORA
    elif mcnl_strength > 0:
        wanted_lora = MCNL_LORA
    if wanted_lora:
        try:
            lora_options = _loader_options("LoraLoaderModelOnly", "lora_name")
        except Exception as e:  # noqa: BLE001
            print(f"lora check skipped: {e}", flush=True)
            return
        if wanted_lora not in lora_options:
            raise RuntimeError(
                f"LoRA not visible to ComfyUI: expected "
                f"{wanted_lora!r}, LoraLoaderModelOnly offers: "
                f"{lora_options}. The baked file should be at "
                f"/app/baked_models/loras/{wanted_lora}."
            )


def upload_image(image_bytes: bytes, filename: str) -> str:
    files = {"image": (filename, image_bytes, "image/png")}
    data = {"overwrite": "true"}
    r = requests.post(
        f"{COMFY_BASE}/upload/image", files=files, data=data, timeout=60
    )
    r.raise_for_status()
    return r.json()["name"]


def load_workflow(mode: str, mcnl_strength: float = 0.0) -> dict:
    if mode == "lightning":
        path = WORKFLOW_LIGHTNING
    elif mcnl_strength > 0:
        path = WORKFLOW_STOCK_MCNL
    else:
        path = WORKFLOW_STOCK
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def patch_workflow(
    workflow: dict,
    job_input: dict,
    image_name: str,
    image2_name: str | None = None,
) -> dict:
    """Patch the Qwen-Image-Edit API workflow by node id.

    Node ids (identical layout in both workflow files):
      7 LoadImage, 9 positive TextEncodeQwenImageEditPlus,
      10 negative encode (prompt stays ""), 12 KSampler (seed /
      steps / cfg), 14 SaveImage (filename_prefix).
    When a second reference image was uploaded, a LoadImage node is
    added as node 15 and wired as image2 into both encode nodes,
    unscaled — mirroring the official template (only the primary
    image goes through FluxKontextImageScale).
    """
    wf = copy.deepcopy(workflow)
    if MCNL_NODE in wf and job_input.get("mcnl_strength"):
        wf[MCNL_NODE]["inputs"]["strength_model"] = job_input["mcnl_strength"]
    wf[POS_ENCODE_NODE]["inputs"]["prompt"] = job_input["prompt"]
    wf[LOAD_IMAGE_NODE]["inputs"]["image"] = image_name
    wf[KSAMPLER_NODE]["inputs"]["seed"] = job_input["seed"]
    if job_input.get("steps"):
        wf[KSAMPLER_NODE]["inputs"]["steps"] = job_input["steps"]
    if job_input.get("cfg") is not None:
        wf[KSAMPLER_NODE]["inputs"]["cfg"] = job_input["cfg"]
    wf[SAVE_IMAGE_NODE]["inputs"]["filename_prefix"] = job_input["filename_prefix"]
    if image2_name:
        wf[IMAGE2_NODE] = {
            "class_type": "LoadImage",
            "inputs": {"image": image2_name},
            "_meta": {"title": "Load Image 2 (second reference)"},
        }
        for node_id in (POS_ENCODE_NODE, NEG_ENCODE_NODE):
            wf[node_id]["inputs"]["image2"] = [IMAGE2_NODE, 0]
    return wf


def _queue_snapshot() -> str:
    """One-line summary of ComfyUI's queue + device state, for errors."""
    try:
        q = requests.get(f"{COMFY_BASE}/queue", timeout=10).json()
        running = [item[1] for item in q.get("queue_running", [])]
        pending = [item[1] for item in q.get("queue_pending", [])]
        state = f"queue running={running} pending={pending}"
    except Exception as e:  # noqa: BLE001
        state = f"queue unreadable ({e})"
    try:
        stats = requests.get(f"{COMFY_BASE}/system_stats", timeout=10).json()
        devices = stats.get("devices", [])
        if devices:
            d = devices[0]
            state += (
                f"; device={d.get('name')} vram_free={d.get('vram_free')} "
                f"vram_total={d.get('vram_total')}"
            )
    except Exception:  # noqa: BLE001
        pass
    return state


def queue_and_wait(workflow: dict) -> tuple[dict, float]:
    """Queue the workflow; return (outputs, generation_seconds).

    Diagnostics: a rejected prompt raises with ComfyUI's response body
    (node_errors), and a timeout raises with the live queue/device state,
    so a failed job explains itself without worker-log access.
    """
    client_id = str(uuid.uuid4())
    r = requests.post(
        f"{COMFY_BASE}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=60,
    )
    if r.status_code != 200:
        raise RuntimeError(
            f"ComfyUI rejected the prompt (HTTP {r.status_code}): {r.text[:1500]}"
        )
    payload = r.json()
    if payload.get("error") or payload.get("node_errors"):
        raise RuntimeError(
            f"ComfyUI rejected the prompt: error={payload.get('error')} "
            f"node_errors={json.dumps(payload.get('node_errors'))[:1500]}"
        )
    prompt_id = payload["prompt_id"]

    started = time.time()
    deadline = started + MAX_WAIT_SEC
    last_state = "not polled yet"
    while time.time() < deadline:
        time.sleep(POLL_INTERVAL_SEC)
        h = requests.get(f"{COMFY_BASE}/history/{prompt_id}", timeout=30)
        h.raise_for_status()
        history = h.json()
        if prompt_id in history:
            status = history[prompt_id].get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {status}")
            return history[prompt_id].get("outputs", {}), time.time() - started
        last_state = _queue_snapshot()
    raise RuntimeError(
        f"Timed out after {MAX_WAIT_SEC}s waiting for generation "
        f"(prompt_id={prompt_id}, last state: {last_state})"
    )


def find_image(outputs: dict, filename_prefix: str) -> str | None:
    """Find the produced image as a path relative to the output dir.

    History items carry the file's folder in a separate "subfolder"
    field; the bare filename alone cannot locate the file, so always
    carry the subfolder along (same lesson as the H3 worker's videos).
    """
    for node_output in outputs.values():
        for item in node_output.get("images", []) or []:
            filename = item.get("filename", "")
            if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                subfolder = item.get("subfolder", "")
                return os.path.join(subfolder, filename) if subfolder else filename
    candidates = glob.glob(os.path.join(COMFY_OUTPUT_DIR, filename_prefix + "*.png"))
    if candidates:
        newest = max(candidates, key=os.path.getmtime)
        return os.path.relpath(newest, COMFY_OUTPUT_DIR)
    return None


def download_image(filename: str) -> bytes:
    # 1) Direct local path (filename may carry a subfolder).
    local_path = os.path.join(COMFY_OUTPUT_DIR, filename)
    if os.path.exists(local_path):
        with open(local_path, "rb") as f:
            return f.read()
    # 2) Recursive search by basename anywhere under the output dir.
    basename = os.path.basename(filename)
    matches = glob.glob(
        os.path.join(COMFY_OUTPUT_DIR, "**", basename), recursive=True
    )
    if matches:
        with open(matches[0], "rb") as f:
            return f.read()
    # 3) ComfyUI /view, with and without the subfolder parameter.
    subfolder, _, name = filename.rpartition("/")
    attempts = []
    if subfolder:
        attempts.append({"filename": name, "subfolder": subfolder, "type": "output"})
    attempts.append({"filename": name, "type": "output"})
    last_error: Exception | None = None
    for params in attempts:
        try:
            r = requests.get(f"{COMFY_BASE}/view", params=params, timeout=120)
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001 - try the next form
            last_error = e
    # 4) Give up, but report what the output dir actually contains so the
    #    next failure is self-diagnosing from the job error alone.
    listing = []
    for root, _dirs, files in os.walk(COMFY_OUTPUT_DIR):
        for fn in files:
            listing.append(os.path.relpath(os.path.join(root, fn), COMFY_OUTPUT_DIR))
        if len(listing) > 50:
            break
    raise RuntimeError(
        f"image file not retrievable: wanted {filename!r}, "
        f"last /view error: {last_error}, output dir listing: {listing[:50]}"
    )


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

def validate_input(job_input: dict) -> dict:
    if not job_input.get("image"):
        raise ValueError("input.image (base64) is required")
    if not job_input.get("prompt"):
        raise ValueError("input.prompt is required")

    base64.b64decode(job_input["image"], validate=True)
    image2 = job_input.get("image2") or None
    if image2:
        base64.b64decode(image2, validate=True)

    mode = str(job_input.get("mode", "stock")).lower()
    if mode not in ("stock", "lightning"):
        raise ValueError("input.mode must be 'stock' or 'lightning'")

    mcnl_strength = (
        float(job_input["mcnl_strength"])
        if job_input.get("mcnl_strength") is not None
        else 0.0
    )
    if not (0.0 <= mcnl_strength <= 2.0):
        raise ValueError("input.mcnl_strength must be between 0 and 2")
    if mcnl_strength > 0 and mode != "stock":
        raise ValueError(
            "input.mcnl_strength is only supported in stock mode "
            "(worker v2: MCNL + Lightning is untested and not offered)"
        )

    cleaned = {
        "image": job_input["image"],
        "image2": image2,
        "prompt": str(job_input["prompt"]),
        "mode": mode,
        "mcnl_strength": mcnl_strength,
        "steps": int(job_input["steps"]) if job_input.get("steps") else None,
        "cfg": float(job_input["cfg"]) if job_input.get("cfg") is not None else None,
        "seed": int(job_input.get("seed", random.randint(0, 2**31 - 1))),
        "filename_prefix": f"qwen_edit_{uuid.uuid4().hex[:8]}",
    }
    if cleaned["steps"] is not None and not (1 <= cleaned["steps"] <= 100):
        raise ValueError("input.steps must be between 1 and 100")
    if cleaned["cfg"] is not None and not (0.0 <= cleaned["cfg"] <= 20.0):
        raise ValueError("input.cfg must be between 0 and 20")
    return cleaned


def handler(job: dict) -> dict:
    job_input = job.get("input", {}) if isinstance(job, dict) else {}
    try:
        cleaned = validate_input(job_input)

        rejection = check_prompt_allowed(cleaned["prompt"])
        if rejection:
            return {"error": rejection}

        comfy_wait_sec = wait_for_comfy()
        check_models_available(cleaned["mode"], cleaned["mcnl_strength"])
        image_name = upload_image(base64.b64decode(cleaned["image"]), "input.png")
        image2_name = None
        if cleaned["image2"]:
            image2_name = upload_image(
                base64.b64decode(cleaned["image2"]), "input2.png"
            )

        workflow = patch_workflow(
            load_workflow(cleaned["mode"], cleaned["mcnl_strength"]),
            cleaned,
            image_name,
            image2_name,
        )
        outputs, generation_sec = queue_and_wait(workflow)

        filename = find_image(outputs, cleaned["filename_prefix"])
        if not filename:
            return {"error": f"No image output found in ComfyUI outputs: {outputs}"}

        image_bytes = download_image(filename)
        size_mb = len(image_bytes) / (1024 * 1024)
        if size_mb > MAX_BASE64_IMAGE_MB:
            return {
                "error": (
                    f"Image is {size_mb:.1f} MB, too large to return as base64 "
                    f"(limit {MAX_BASE64_IMAGE_MB} MB)."
                ),
                "filename": filename,
            }

        return {
            "image_base64": base64.b64encode(image_bytes).decode("utf-8"),
            "filename": filename,
            "seed": cleaned["seed"],
            "format": "png",
            "timing_sec": {
                "comfy_ready_wait": round(comfy_wait_sec, 1),
                "generation": round(generation_sec, 1),
            },
        }
    except Exception as exc:  # Return a clean error instead of crashing the worker.
        return {"error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    if runpod is None:
        raise SystemExit("runpod package is not installed; see requirements.txt")
    runpod.serverless.start({"handler": handler})
