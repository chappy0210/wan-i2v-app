"""
RunPod Serverless handler for pi-H3 1.5 (FL2VA, DWD, 2/4 steps) via
ComfyUI + ComfyUI-piFlow. TESTBED ONLY (endpoint minimax-h3); the
production cache endpoint keeps worker v14 / ComfyUI v0.44.0.

Base weights come from the Model Cache snapshot (fallback: Global
Volume models/), the pi-H3 DWD adapters and the Unlocked LoRA from
the Global Volume loras/ folders (start.sh symlink merge). Dense
attention: the official workflow's BlockSparseAttention node is
deliberately omitted (built-in Sol-Attn degrades pi-H3 per upstream
docs; Spark/KJ-Sol add compat/compile risk) so the comparison with
Turbo is apples-to-apples.

Model chain: UNETLoader (FL2VA INT8) -> Load LakonLab Adapter
(2- or 4-step DWD, strength 1.0) -> Unlocked LoRA (optional,
bypassed when strength 0/null) -> MiniMaxH3SigmaShift 12/3 ->
BasicGuider / pi-Flow Scheduler (min_raw_t=0, max_raw_t=1.0,
final_step_size_scale=0.5) -> euler -> DWD Decode (video) +
VAEDecodeAudio (audio) -> CreateVideo 24fps -> SaveVideo.

Input (job["input"])
--------------------
{
  "image": "<base64-encoded PNG/JPEG>",   # required, first frame
  "prompt": "integrated_multimodal_description: ...",  # required,
                                          # official format preferred
  "width": 640, "height": 960,            # optional
  "duration": 5.0,                        # optional seconds (4-15)
  "pih3_steps": 2,                        # 2 or 4 (adapter+schedule)
  "seed": 261662374822964,                # optional, random if omitted
  "unlocked_strength": 0.5                # optional, default 0.5;
                                          #   0 or null = do not apply
}

Output
------
{"video_base64": "...", "filename": "...", "seed": ..., "format": "mp4",
 "pih3_steps": 2, "adapter": "...", "timing_sec": {...}}
or {"error": "..."} on failure (COMPLETED job with error field, the
existing worker convention).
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
WORKFLOW_PIH3 = os.environ.get(
    "WORKFLOW_PIH3", "/app/workflow/minimax_h3_pih3_api.json"
)
COMFY_OUTPUT_DIR = os.environ.get("COMFY_OUTPUT_DIR", "/comfyui/output")

DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 960
DEFAULT_DURATION = 5.0
FPS = 24

MAX_BASE64_VIDEO_MB = int(os.environ.get("MAX_BASE64_VIDEO_MB", "15"))
POLL_INTERVAL_SEC = 5
# Internal deadline: pi-H3 runs are 2/4 steps, so anything past
# 300 s is a hang, not a slow generation. Capping here bounds
# one run at ~$0.158 (300 s x $1.89/hr) instead of the
# endpoint execution timeout.
MAX_WAIT_SEC = int(os.environ.get("MAX_WAIT_SEC", "300"))

# Node ids in workflow/minimax_h3_pih3_api.json.
ADAPTER_NODE = "140"
LORA_UNLOCKED_NODE = "146"
SCHEDULER_NODE = "124"
DEFAULT_UNLOCKED_STRENGTH = 0.5
ADAPTER_BY_STEPS = {
    2: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
    4: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
}
UNLOCKED_LORA = "MMH3-I2V-NSFWUnlockedV2-lora.safetensors"
REQUIRED_NODE_CLASSES = (
    "MiniMaxH3ImageToVideo",
    "Load LakonLab Adapter",
    "pi-Flow Scheduler",
    "DWD Decode",
    "MiniMaxH3SigmaShift",
)


# ---------------------------------------------------------------------------
# Safety guard (same policy as the Wan worker)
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


EXPECTED_UNET = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"


def _combo_options(class_type: str, input_name: str) -> list:
    r = requests.get(f"{COMFY_BASE}/object_info/{class_type}", timeout=30)
    r.raise_for_status()
    info = r.json().get(class_type, {})
    required = info.get("input", {}).get("required", {})
    optional = info.get("input", {}).get("optional", {})
    spec = required.get(input_name) or optional.get(input_name) or [[]]
    return spec[0] if spec else []


def check_models_available(cleaned: dict) -> None:
    """Fail fast (before billed generation time is burned) if the
    pi-H3 node classes or weight files are not visible to ComfyUI.

    Unlike the volume worker, a failed check here is a hard error:
    this worker exists only for the pi-H3 test, so silently trying
    anyway would just spend the test budget on a known-broken setup.
    """
    r = requests.get(f"{COMFY_BASE}/object_info", timeout=60)
    r.raise_for_status()
    present = set(r.json().keys())
    missing = [c for c in REQUIRED_NODE_CLASSES if c not in present]
    if missing:
        raise RuntimeError(
            f"Required ComfyUI node classes missing: {missing}. "
            "ComfyUI-piFlow failed to import or ComfyUI < 0.45.0; "
            "check the worker log tail for the import error."
        )
    unets = _combo_options("UNETLoader", "unet_name")
    if EXPECTED_UNET not in unets:
        raise RuntimeError(
            f"FL2VA diffusion model not visible to ComfyUI: expected "
            f"{EXPECTED_UNET!r}, UNETLoader offers: {unets}"
        )
    loras = _combo_options("LoraLoaderModelOnly", "lora_name")
    adapter = ADAPTER_BY_STEPS[cleaned["pih3_steps"]]
    if adapter not in loras:
        raise RuntimeError(
            f"pi-H3 adapter not visible to ComfyUI: expected {adapter!r} "
            f"in the volume loras folders; LoraLoaderModelOnly offers: {loras}"
        )
    if cleaned.get("unlocked_strength") is not None and UNLOCKED_LORA not in loras:
        raise RuntimeError(
            f"Unlocked LoRA not visible to ComfyUI: expected "
            f"{UNLOCKED_LORA!r}; LoraLoaderModelOnly offers: {loras}"
        )


def upload_image(image_bytes: bytes, filename: str) -> str:
    files = {"image": (filename, image_bytes, "image/png")}
    data = {"overwrite": "true"}
    r = requests.post(
        f"{COMFY_BASE}/upload/image", files=files, data=data, timeout=60
    )
    r.raise_for_status()
    return r.json()["name"]


def load_workflow() -> dict:
    with open(WORKFLOW_PIH3, "r", encoding="utf-8") as f:
        return json.load(f)


def frames_for_duration(duration_sec: float) -> int:
    """H3 frame counts follow the template's rule: at 24 fps, counts are
    aligned to 5 + 17k (124 frames = ~5s). Mirrors the official template's
    ComfyMathExpression: max(5, round(d*24)) + (5 - (max(5, round(d*24)) % 17)) % 17
    """
    base = max(5, round(duration_sec * FPS))
    return base + (5 - (base % 17)) % 17


def _bypass_lora_node(wf: dict, node_id: str) -> None:
    """Remove a LoraLoaderModelOnly node from the workflow, rewiring
    every consumer of its output to the node's own model input so the
    model chain stays connected end to end."""
    source = wf[node_id]["inputs"]["model"]
    for node in wf.values():
        inputs = node.get("inputs", {})
        for key, value in inputs.items():
            if isinstance(value, list) and len(value) == 2 and value[0] == node_id:
                inputs[key] = list(source)
    del wf[node_id]


def patch_workflow(workflow: dict, job_input: dict, image_name: str) -> dict:
    """Patch the pi-H3 FL2VA API workflow by node id.

    Node ids: 92 SaveVideo, 124 pi-Flow Scheduler, 129 RandomNoise,
    136 MiniMaxH3ImageToVideo, 137 LoadImage,
    140 Load LakonLab Adapter, 146 Unlocked LoRA.
    pih3_steps switches BOTH the adapter file and the scheduler step
    count, mirroring the official workflow's linked switch.
    """
    wf = copy.deepcopy(workflow)
    wf["136"]["inputs"]["prompt"] = job_input["prompt"]
    wf["136"]["inputs"]["width"] = job_input["width"]
    wf["136"]["inputs"]["height"] = job_input["height"]
    wf["136"]["inputs"]["length"] = frames_for_duration(job_input["duration"])
    wf["129"]["inputs"]["noise_seed"] = job_input["seed"]
    wf["137"]["inputs"]["image"] = image_name
    wf[ADAPTER_NODE]["inputs"]["adapter_name"] = ADAPTER_BY_STEPS[
        job_input["pih3_steps"]
    ]
    wf[SCHEDULER_NODE]["inputs"]["steps"] = job_input["pih3_steps"]
    wf["92"]["inputs"]["filename_prefix"] = job_input["filename_prefix"]
    if job_input.get("unlocked_strength") is not None:
        wf[LORA_UNLOCKED_NODE]["inputs"]["strength_model"] = job_input[
            "unlocked_strength"
        ]
    else:
        _bypass_lora_node(wf, LORA_UNLOCKED_NODE)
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
    # Stop the hung generation so it does not keep burning billed
    # time after this job has already failed.
    try:
        requests.post(f"{COMFY_BASE}/interrupt", timeout=10)
    except Exception:  # noqa: BLE001 - best effort only
        pass
    raise RuntimeError(
        f"Timed out after {MAX_WAIT_SEC}s waiting for generation "
        f"(prompt_id={prompt_id}, last state: {last_state})"
    )


def find_video(outputs: dict, filename_prefix: str) -> str | None:
    """Find the produced video as a path relative to the output dir.

    The workflow's SaveVideo filename_prefix contains a folder
    ("video/h3_..."), so history items carry the file's folder in a
    separate "subfolder" field. The bare filename alone cannot locate
    the file (learned from a 404 on /view in the first endpoint test),
    so always carry the subfolder along.
    """
    for node_output in outputs.values():
        for key in ("gifs", "videos", "images"):
            for item in node_output.get(key, []) or []:
                filename = item.get("filename", "")
                if filename.lower().endswith((".mp4", ".webm")):
                    subfolder = item.get("subfolder", "")
                    return os.path.join(subfolder, filename) if subfolder else filename
    candidates = glob.glob(os.path.join(COMFY_OUTPUT_DIR, filename_prefix + "*.mp4"))
    if candidates:
        newest = max(candidates, key=os.path.getmtime)
        return os.path.relpath(newest, COMFY_OUTPUT_DIR)
    return None


def download_video(filename: str) -> bytes:
    # 1) Direct local path (filename may carry a subfolder, e.g. video/...).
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
        f"video file not retrievable: wanted {filename!r}, "
        f"last /view error: {last_error}, output dir listing: {listing[:50]}"
    )


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

def _parse_lora_strength(job_input: dict, key: str, default) -> float | None:
    """Parse an optional LoRA strength: a number applies the LoRA,
    0 or null (or the default, when the default is None) disables it."""
    raw = job_input.get(key, default)
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"input.{key} must be a number")
    if value == 0:
        return None
    if not -2.0 <= value <= 2.0:
        raise ValueError(f"input.{key} must be between -2 and 2 (0 disables the LoRA)")
    return value


def validate_input(job_input: dict) -> dict:
    if not job_input.get("image"):
        raise ValueError("input.image (base64) is required")
    if not job_input.get("prompt"):
        raise ValueError("input.prompt is required")

    base64.b64decode(job_input["image"], validate=True)

    pih3_steps = int(job_input.get("pih3_steps", 2))
    if pih3_steps not in ADAPTER_BY_STEPS:
        raise ValueError("input.pih3_steps must be 2 or 4")

    cleaned = {
        "image": job_input["image"],
        "prompt": str(job_input["prompt"]),
        "width": int(job_input.get("width", DEFAULT_WIDTH)),
        "height": int(job_input.get("height", DEFAULT_HEIGHT)),
        "duration": float(job_input.get("duration", DEFAULT_DURATION)),
        "pih3_steps": pih3_steps,
        "seed": int(job_input.get("seed", random.randint(0, 2**31 - 1))),
        "filename_prefix": f"video/h3_{uuid.uuid4().hex[:8]}",
        "unlocked_strength": _parse_lora_strength(
            job_input, "unlocked_strength", DEFAULT_UNLOCKED_STRENGTH
        ),
    }
    if cleaned["width"] <= 0 or cleaned["height"] <= 0:
        raise ValueError("width/height must be positive")
    if not (4.0 <= cleaned["duration"] <= 15.0):
        raise ValueError("duration must be between 4 and 15 seconds")
    return cleaned


def handler(job: dict) -> dict:
    job_input = job.get("input", {}) if isinstance(job, dict) else {}
    try:
        cleaned = validate_input(job_input)

        rejection = check_prompt_allowed(cleaned["prompt"])
        if rejection:
            return {"error": rejection}

        comfy_wait_sec = wait_for_comfy()
        check_models_available(cleaned)
        image_bytes = base64.b64decode(cleaned["image"])
        image_name = upload_image(image_bytes, "input.png")

        workflow = patch_workflow(load_workflow(), cleaned, image_name)
        outputs, generation_sec = queue_and_wait(workflow)

        filename = find_video(outputs, cleaned["filename_prefix"])
        if not filename:
            return {"error": f"No video output found in ComfyUI outputs: {outputs}"}

        video_bytes = download_video(filename)
        size_mb = len(video_bytes) / (1024 * 1024)
        if size_mb > MAX_BASE64_VIDEO_MB:
            return {
                "error": (
                    f"Video is {size_mb:.1f} MB, too large to return as base64 "
                    f"(limit {MAX_BASE64_VIDEO_MB} MB)."
                ),
                "filename": filename,
            }

        return {
            "video_base64": base64.b64encode(video_bytes).decode("utf-8"),
            "filename": filename,
            "seed": cleaned["seed"],
            "format": "mp4",
            "pih3_steps": cleaned["pih3_steps"],
            "adapter": ADAPTER_BY_STEPS[cleaned["pih3_steps"]],
            "unlocked_strength": cleaned["unlocked_strength"],
            "width": cleaned["width"],
            "height": cleaned["height"],
            "duration": cleaned["duration"],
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
