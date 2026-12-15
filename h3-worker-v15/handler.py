"""
RunPod Serverless handler for MiniMax H3 via ComfyUI, using RunPod's
Model Cache instead of a Network Volume. (v15 candidate: v14 plus a
third mode, "pih3" — pi-H3 1.5 FL2VA DWD distillation at 2/4 steps.
Image is published to the PRIVATE GHCR package
ghcr.io/chappy0210/h3-worker-private; see BUILD_RUN.md.)

How it works
------------
The endpoint's "Model" field is set to the Hugging Face repo
``Comfy-Org/MiniMax-H3``. RunPod pre-downloads that repo onto worker hosts
(outside billed time) at:

    /runpod-volume/huggingface-cache/hub/models--Comfy-Org--MiniMax-H3/
        snapshots/<commit-hash>/
            diffusion_models/  text_encoders/  vae/  loras/  ...

start.sh resolves that snapshot directory and generates ComfyUI's
extra_model_paths.yaml so the workflow's loaders find the files by name.
ComfyUI is started separately (see start.sh) on http://127.0.0.1:8188 .
This handler uploads the input image, patches the selected H3 workflow,
queues it, and returns the video as base64. The worker does not depend
on any Network/Global Volume: base weights come from the Model Cache,
every LoRA and both pi-H3 adapters are baked into the image.

Modes (input "mode")
--------------------
  "stock"  (default)  BasicScheduler; steps default 20, "steps" may
                      override (the app sends 8).
  "turbo"             4 steps + the variant's Turbo LoRA at 1.0
                      (FL2VA: baked v1.3; Ref2VA: cache v0.1).
  "pih3"              pi-H3 1.5 (FL2VA only): Load LakonLab Adapter
                      (2- or 4-step DWD adapter, baked in) -> optional
                      LoRA chain (same nodes/inputs as FL2VA stock) ->
                      MiniMaxH3SigmaShift 12/3 -> [BlockSparseAttention
                      when attention="sol"] -> euler + pi-Flow
                      Scheduler (min_raw_t=0, max_raw_t=1.0,
                      final_step_size_scale=0.5) -> DWD Decode +
                      VAEDecodeAudio. Requires "pih3_steps" (2|4);
                      "attention" is "sol" (default) or "dense".
                      "steps" must NOT be sent with mode="pih3", and
                      "pih3_steps"/"attention" must NOT be sent with
                      the other modes — ambiguous combinations are
                      rejected before any billed generation starts.

Model variants
--------------
``model_variant`` selects the H3 task for stock/turbo:

  "ref2va" (default)  MiniMaxH3ReferenceToVideo with the Ref2VA weights;
                      the image is a *reference* the model re-renders
                      into the prompted scene. This is the v4 behavior.
  "fl2va"             MiniMaxH3ImageToVideo with the FL2VA weights; the
                      image becomes the video's literal first frame,
                      which preserves the person/scene far more strongly.

mode="pih3" is FL2VA-only (pi-H3 has no Ref2VA adapter): sending
model_variant="ref2va" with mode="pih3" is an error; omitting
model_variant in pih3 mode means fl2va.

Backward compatibility: every request the v14 worker accepted produces
the same workflow here. New output fields (mode, node_timing_sec,
device, versions, and the pih3 fields) are additive only.

Optional LoRAs
--------------
LoRAs that are not part of Comfy-Org/MiniMax-H3 are baked into the
image at build time (Dockerfile); start.sh registers their folder as
an extra loras path. Chain (applied to the UNET output, in this order;
in pih3 mode the adapter node 140 sits between the UNET and 146):
  146  Unlocked LoRA  (MMH3-I2V-NSFWUnlockedV2-lora.safetensors)
  149  PenisHelper V2 (MMH3-Hybrid-PenisHelperV2-lora.safetensors;
                       FL2VA workflows only, v10)
  150  HMPussy stills (Vagina_minimax-h3_epoch20.safetensors;
                       FL2VA workflows only, v10)
  151  HMPussy video  (hmpussy_v6_epoch30.safetensors, LoKr;
                       FL2VA workflows only, v10)
  152  HMPenis V2     (HMPenis_v2_e35.safetensors;
                       FL2VA workflows only, v11)
  153  HMCumshot V2   (HMCumshot_V2.safetensors, LoKr; v12)
  154  Deepthroat     (MMH3-I2V-Deepthroat-lora.safetensors; v14)
  155  CloseUpBlowjob (MMH3-I2V-CloseUpBlowjob-lora.safetensors; v14)
  145  Turbo LoRA     (turbo workflows only, always applied there)
An absent/null/0 strength bypasses the node: it is removed from the
submitted workflow with its consumers rewired to the node's own model
input, so ComfyUI never tries to load the file. Note the pih3 testbed
worker defaulted unlocked_strength to 0.5; v15 keeps the v14
production rule (absent = off) in every mode, so callers must send
0.5 explicitly.

Input (job["input"])
--------------------
{
  "image": "<base64-encoded PNG/JPEG>",   # required, the reference image
  "prompt": "... <Picture 1> ...",        # required
  "width": 864,                           # optional, default 864
  "height": 480,                          # optional, default 480
  "duration": 5.0,                        # optional seconds, default 5 (4-15)
  "mode": "stock" | "turbo" | "pih3",     # optional, default "stock"
  "model_variant": "ref2va" | "fl2va",    # optional, default "ref2va"
                                          #   (pih3: fl2va only)
  "steps": 20,                            # optional override (not pih3)
  "pih3_steps": 2,                        # required for pih3: 2 | 4
  "attention": "sol" | "dense",           # pih3 only, default "sol"
  "seed": 42,                             # optional, random if omitted
  "unlocked_strength": 0.5                # optional, default null (off);
                                          #   0 or null = do not apply
  "penis_helper_strength": 0.5,           # optional, FL2VA only, v10;
                                          #   default null (off)
  "vagina_strength": 1.0,                 # optional, FL2VA only, v10
  "hmpussy_strength": 0.35,               # optional, FL2VA only, v10
  "hmpenis_strength": 1.0,                # optional, FL2VA only, v11
  "cumshot_strength": 0.7,                # optional, FL2VA only, v12
  "deepthroat_strength": 1.0,             # optional, FL2VA only, v14
  "closeupbj_strength": 1.0,              # optional, FL2VA only, v14
  "ref_image_size": "max",                # optional, Ref2VA only, v13;
                                          #   "match" (default) | "max"
  "mute": false                           # optional, v9: strip audio
                                          #   (works in pih3 mode too)
}

Output
------
{"video_base64": "...", "filename": "...", "seed": 42, "format": "mp4",
 "mode": ..., "timing_sec": {...}, "node_timing_sec": {...},
 "device": {...}, "versions": {...}}
plus, in pih3 mode, "pih3_steps" / "attention" / "adapter".
Or {"error": "..."} on failure (COMPLETED job with error field, the
existing worker convention).
"""

import base64
import copy
import glob
import json
import os
import random
import threading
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
    "WORKFLOW_STOCK", "/app/workflow/minimax_h3_r2v_api_stock.json"
)
WORKFLOW_TURBO = os.environ.get(
    "WORKFLOW_TURBO", "/app/workflow/minimax_h3_r2v_api_turbo.json"
)
WORKFLOW_FL2VA_STOCK = os.environ.get(
    "WORKFLOW_FL2VA_STOCK", "/app/workflow/minimax_h3_i2v_api_stock.json"
)
WORKFLOW_FL2VA_TURBO = os.environ.get(
    "WORKFLOW_FL2VA_TURBO", "/app/workflow/minimax_h3_i2v_api_turbo.json"
)
WORKFLOW_PIH3 = os.environ.get(
    "WORKFLOW_PIH3", "/app/workflow/minimax_h3_pih3_api.json"
)
WORKFLOW_PIH3_SOL = os.environ.get(
    "WORKFLOW_PIH3_SOL", "/app/workflow/minimax_h3_pih3_sol_api.json"
)
COMFY_OUTPUT_DIR = os.environ.get("COMFY_OUTPUT_DIR", "/comfyui/output")

DEFAULT_WIDTH = 864
DEFAULT_HEIGHT = 480
DEFAULT_DURATION = 5.0
FPS = 24

MAX_BASE64_VIDEO_MB = int(os.environ.get("MAX_BASE64_VIDEO_MB", "15"))
# 1 s polling (from the pi-H3 testbed worker): the v14 5 s interval
# added up to 5 s of quantization error to the measured generation
# time. The extra /history calls are local and unbilled.
POLL_INTERVAL_SEC = 1
# Internal deadlines. stock/turbo keep the v14 cap (1200 s; shortening
# it needs measured evidence for long stock runs — plan phase 2).
# pi-H3 runs are 2/4 steps, so anything past 300 s is a hang, not a
# slow generation (testbed-proven cap); on timeout the handler also
# interrupts ComfyUI so the hung generation stops burning billed time.
MAX_WAIT_SEC = int(os.environ.get("MAX_WAIT_SEC", "1200"))  # 20 min hard cap
PIH3_MAX_WAIT_SEC = int(os.environ.get("PIH3_MAX_WAIT_SEC", "300"))

# The diffusion weights each variant expects to find in the cache
# snapshot. check_models_available names the file explicitly when it
# is missing.
EXPECTED_UNET = {
    "ref2va": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "fl2va": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
}

# Optional LoRA chain node ids (see module docstring). 146 exists in
# all workflows; 149-155 exist only in the FL2VA workflows (stock,
# turbo and both pih3 workflows share the same ids/order).
LORA_UNLOCKED_NODE = "146"
LORA_PENIS_HELPER_NODE = "149"
LORA_VAGINA_NODE = "150"
LORA_HMPUSSY_NODE = "151"
LORA_HMPENIS_NODE = "152"
LORA_CUMSHOT_NODE = "153"
LORA_DEEPTHROAT_NODE = "154"
LORA_CLOSEUPBJ_NODE = "155"

# pi-H3 (v15). Node ids in workflow/minimax_h3_pih3{,_sol}_api.json:
# 140 Load LakonLab Adapter, 124 pi-Flow Scheduler, 148 SigmaShift,
# 157 BlockSparseAttention (sol workflow only; 149-155 are the LoRA
# chain, so the testbed's 149 was renumbered).
ADAPTER_NODE = "140"
SCHEDULER_NODE = "124"
ADAPTER_BY_STEPS = {
    2: "pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors",
    4: "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors",
}
ATTENTION_MODES = ("sol", "dense")
DEFAULT_ATTENTION = "sol"
PIH3_REQUIRED_NODE_CLASSES = (
    "MiniMaxH3ImageToVideo",
    "Load LakonLab Adapter",
    "pi-Flow Scheduler",
    "DWD Decode",
    "MiniMaxH3SigmaShift",
)
# Baked LoRA file per strength input, for the pih3 pre-flight check
# (a requested LoRA that ComfyUI cannot see must fail before billed
# generation time is burned, not inside it).
LORA_FILE_BY_INPUT = {
    "unlocked_strength": "MMH3-I2V-NSFWUnlockedV2-lora.safetensors",
    "penis_helper_strength": "MMH3-Hybrid-PenisHelperV2-lora.safetensors",
    "vagina_strength": "Vagina_minimax-h3_epoch20.safetensors",
    "hmpussy_strength": "hmpussy_v6_epoch30.safetensors",
    "hmpenis_strength": "HMPenis_v2_e35.safetensors",
    "cumshot_strength": "HMCumshot_V2.safetensors",
    "deepthroat_strength": "MMH3-I2V-Deepthroat-lora.safetensors",
    "closeupbj_strength": "MMH3-I2V-CloseUpBlowjob-lora.safetensors",
}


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


def system_info() -> dict:
    """GPU + version record for the job output (best effort).

    Proves which GPU and which ComfyUI/Python/PyTorch build actually
    ran (the pi-H3 testbed worker recorded this; v15 keeps it for
    every mode so the 0.45.0/cu130 regression is auditable per job).
    """
    info = {"device": {}, "versions": {}}
    try:
        stats = requests.get(f"{COMFY_BASE}/system_stats", timeout=10).json()
        system = stats.get("system", {})
        info["versions"] = {
            "comfyui": system.get("comfyui_version"),
            "python": system.get("python_version"),
            "pytorch": system.get("pytorch_version"),
        }
        devices = stats.get("devices", [])
        if devices:
            d = devices[0]
            info["device"] = {
                "name": d.get("name"),
                "type": d.get("type"),
                "vram_total": d.get("vram_total"),
                "vram_free": d.get("vram_free"),
            }
    except Exception:  # noqa: BLE001 - diagnostics must not fail the job
        pass
    return info


def _combo_options(class_type: str, input_name: str) -> list:
    r = requests.get(f"{COMFY_BASE}/object_info/{class_type}", timeout=30)
    r.raise_for_status()
    info = r.json().get(class_type, {})
    required = info.get("input", {}).get("required", {})
    optional = info.get("input", {}).get("optional", {})
    spec = required.get(input_name) or optional.get(input_name) or [[]]
    return spec[0] if spec else []


def check_models_available(cleaned: dict) -> None:
    """Fail fast (and informatively) if the weights/nodes this job
    needs are not visible to ComfyUI, instead of hanging inside a
    generation.

    stock/turbo keep the v14 behavior exactly: the check itself
    failing (network/parse) is logged and generation proceeds; only a
    positively-missing UNET is an error. pih3 is a hard check (the
    testbed rule): node classes, FL2VA weights, the selected adapter
    and every requested LoRA file must be visible, because a missing
    piFlow import or adapter would otherwise burn billed time on a
    known-broken setup.
    """
    if cleaned["mode"] == "pih3":
        r = requests.get(f"{COMFY_BASE}/object_info", timeout=60)
        r.raise_for_status()
        present = set(r.json().keys())
        required = list(PIH3_REQUIRED_NODE_CLASSES)
        if cleaned.get("attention") == "sol":
            required.append("BlockSparseAttention")
        missing = [c for c in required if c not in present]
        if missing:
            raise RuntimeError(
                f"Required ComfyUI node classes missing: {missing}. "
                "ComfyUI-piFlow failed to import or ComfyUI < 0.45.0; "
                "check the worker log tail for the import error."
            )
        unets = _combo_options("UNETLoader", "unet_name")
        if EXPECTED_UNET["fl2va"] not in unets:
            raise RuntimeError(
                f"FL2VA diffusion model not visible to ComfyUI: expected "
                f"{EXPECTED_UNET['fl2va']!r}, UNETLoader offers: {unets}"
            )
        loras = _combo_options("LoraLoaderModelOnly", "lora_name")
        adapter = ADAPTER_BY_STEPS[cleaned["pih3_steps"]]
        if adapter not in loras:
            raise RuntimeError(
                f"pi-H3 adapter not visible to ComfyUI: expected {adapter!r} "
                f"among the baked loras; LoraLoaderModelOnly offers: {loras}"
            )
        for key, filename in LORA_FILE_BY_INPUT.items():
            if cleaned.get(key) is not None and filename not in loras:
                raise RuntimeError(
                    f"Requested LoRA not visible to ComfyUI: input.{key} "
                    f"needs {filename!r}; LoraLoaderModelOnly offers: {loras}"
                )
        return

    model_variant = cleaned["model_variant"]
    expected_unet = EXPECTED_UNET[model_variant]
    try:
        options = _combo_options("UNETLoader", "unet_name")
    except Exception as e:  # noqa: BLE001 - report and let generation try anyway
        print(f"model check skipped: {e}", flush=True)
        return
    if expected_unet not in options:
        raise RuntimeError(
            f"H3 diffusion model not visible to ComfyUI: expected "
            f"{expected_unet!r} for model_variant={model_variant!r}, "
            f"UNETLoader offers: {options}. If this is the FL2VA file, "
            f"the Model Cache snapshot of Comfy-Org/MiniMax-H3 on this "
            f"host does not contain the FL2VA weights."
        )


def upload_image(image_bytes: bytes, filename: str) -> str:
    files = {"image": (filename, image_bytes, "image/png")}
    data = {"overwrite": "true"}
    r = requests.post(
        f"{COMFY_BASE}/upload/image", files=files, data=data, timeout=60
    )
    r.raise_for_status()
    return r.json()["name"]


def load_workflow(cleaned: dict) -> dict:
    if cleaned["mode"] == "pih3":
        path = WORKFLOW_PIH3_SOL if cleaned["attention"] == "sol" else WORKFLOW_PIH3
    elif cleaned["model_variant"] == "fl2va":
        path = WORKFLOW_FL2VA_TURBO if cleaned["mode"] == "turbo" else WORKFLOW_FL2VA_STOCK
    else:
        path = WORKFLOW_TURBO if cleaned["mode"] == "turbo" else WORKFLOW_STOCK
    with open(path, "r", encoding="utf-8") as f:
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
    """Patch the selected H3 API workflow by node id.

    Node ids (identical layout in every workflow file):
      92 SaveVideo, 124 scheduler (BasicScheduler, or pi-Flow
          Scheduler in pih3), 129 RandomNoise (seed),
      136 MiniMaxH3ReferenceToVideo (ref2va) or MiniMaxH3ImageToVideo
          (fl2va/pih3) -- both expose prompt/width/height/length,
      137 LoadImage, 140 Load LakonLab Adapter (pih3 only),
      145 Turbo LoRA (turbo workflows only), 146 Unlocked LoRA,
      149-155 optional act LoRAs (FL2VA/pih3 only).
    In pih3 mode, pih3_steps switches BOTH the adapter file and the
    pi-Flow Scheduler step count, mirroring the official workflow's
    linked switch.
    """
    wf = copy.deepcopy(workflow)
    wf["136"]["inputs"]["prompt"] = job_input["prompt"]
    wf["136"]["inputs"]["width"] = job_input["width"]
    wf["136"]["inputs"]["height"] = job_input["height"]
    wf["136"]["inputs"]["length"] = frames_for_duration(job_input["duration"])
    # Ref2VA only (v13): node 136 exposes ref_image_size ("match" scales
    # each reference to the generation's pixel area; "max" feeds it at
    # up to a 2048px short edge for best identity fidelity, at several
    # times the sampling cost). The FL2VA node has no such input, so
    # patch only when the key exists.
    if "ref_image_size" in wf["136"]["inputs"]:
        wf["136"]["inputs"]["ref_image_size"] = job_input.get(
            "ref_image_size", "match"
        )
    wf["129"]["inputs"]["noise_seed"] = job_input["seed"]
    wf["137"]["inputs"]["image"] = image_name
    if job_input["mode"] == "pih3":
        wf[ADAPTER_NODE]["inputs"]["adapter_name"] = ADAPTER_BY_STEPS[
            job_input["pih3_steps"]
        ]
        wf[SCHEDULER_NODE]["inputs"]["steps"] = job_input["pih3_steps"]
    elif job_input.get("steps"):
        wf["124"]["inputs"]["steps"] = job_input["steps"]
    wf["92"]["inputs"]["filename_prefix"] = job_input["filename_prefix"]
    # Optional LoRA. If it is not applied, bypass its node so the baked
    # LoRA file is never loaded (an app payload without the field then
    # produces exactly the workflow the v4 worker submitted).
    if job_input.get("unlocked_strength") is not None:
        wf[LORA_UNLOCKED_NODE]["inputs"]["strength_model"] = job_input[
            "unlocked_strength"
        ]
    else:
        _bypass_lora_node(wf, LORA_UNLOCKED_NODE)
    # v10: additional optional LoRAs (FL2VA workflows only, pih3
    # included). Same apply-or-bypass mechanics as the Unlocked LoRA
    # above; workflows that do not carry these nodes (Ref2VA) ignore
    # the inputs.
    for node_id, key in (
        (LORA_PENIS_HELPER_NODE, "penis_helper_strength"),
        (LORA_VAGINA_NODE, "vagina_strength"),
        (LORA_HMPUSSY_NODE, "hmpussy_strength"),
        (LORA_HMPENIS_NODE, "hmpenis_strength"),
        (LORA_CUMSHOT_NODE, "cumshot_strength"),
        (LORA_DEEPTHROAT_NODE, "deepthroat_strength"),
        (LORA_CLOSEUPBJ_NODE, "closeupbj_strength"),
    ):
        if node_id not in wf:
            continue
        if job_input.get(key) is not None:
            wf[node_id]["inputs"]["strength_model"] = job_input[key]
        else:
            _bypass_lora_node(wf, node_id)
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


class NodeTimer:
    """Per-node execution timing from ComfyUI's websocket events.

    Best effort only: any failure leaves timing empty and never
    affects the job. Node duration = time from its "executing"
    event until the next node's "executing" event (or the final
    "execution_success" / "executing" with node null).
    """

    def __init__(self, client_id: str, workflow: dict):
        self.client_id = client_id
        self.class_by_node = {
            node_id: node.get("class_type", "?")
            for node_id, node in workflow.items()
        }
        self.prompt_id = None
        self.events = []  # (monotonic_ts, kind, node_id)
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _run(self) -> None:
        try:
            import websocket  # websocket-client, in requirements.txt
        except ImportError:
            return
        ws = None
        try:
            ws = websocket.create_connection(
                f"ws://{COMFY_HOST}:{COMFY_PORT}/ws?clientId={self.client_id}",
                timeout=10,
            )
            ws.settimeout(2)
            while not self._stop.is_set():
                try:
                    message = ws.recv()
                except Exception:  # noqa: BLE001 - timeout or close
                    if self._stop.is_set():
                        break
                    continue
                if isinstance(message, bytes):
                    continue  # binary preview frames
                try:
                    payload = json.loads(message)
                except (TypeError, ValueError):
                    continue
                kind = payload.get("type")
                data = payload.get("data") or {}
                if self.prompt_id and data.get("prompt_id") not in (
                    None,
                    self.prompt_id,
                ):
                    continue
                if kind == "executing":
                    self.events.append(
                        (time.monotonic(), "executing", data.get("node"))
                    )
                elif kind in ("execution_success", "execution_error"):
                    self.events.append((time.monotonic(), kind, None))
        except Exception:  # noqa: BLE001 - timing must not fail the job
            pass
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:  # noqa: BLE001
                    pass

    def durations(self) -> dict:
        """{node_id: {"class_type": ..., "sec": ...}} in execution order."""
        result = {}
        current_node = None
        current_start = None
        for ts, kind, node_id in self.events:
            if kind == "executing" and node_id == current_node:
                continue
            if current_node is not None and current_start is not None:
                entry = result.setdefault(
                    str(current_node),
                    {
                        "class_type": self.class_by_node.get(
                            str(current_node), "?"
                        ),
                        "sec": 0.0,
                    },
                )
                entry["sec"] = round(entry["sec"] + (ts - current_start), 2)
            if kind == "executing":
                current_node = node_id
                current_start = ts if node_id is not None else None
            else:  # execution_success / execution_error
                current_node = None
                current_start = None
        return result


def _history_timing(status: dict) -> dict:
    """Execution window from history status messages (ms timestamps),
    as a cross-check on the websocket node timing."""
    stamps = {}
    for event, data in status.get("messages", []) or []:
        if isinstance(data, dict) and "timestamp" in data:
            stamps[event] = data["timestamp"]
    timing = {}
    if "execution_start" in stamps and "execution_success" in stamps:
        timing["history_execution_sec"] = round(
            (stamps["execution_success"] - stamps["execution_start"]) / 1000.0, 2
        )
    return timing


def queue_and_wait(workflow: dict, max_wait_sec: int) -> tuple[dict, float, dict]:
    """Queue the workflow; return (outputs, generation_seconds, timing).

    Diagnostics: a rejected prompt raises with ComfyUI's response body
    (node_errors), and a timeout raises with the live queue/device state,
    so a failed job explains itself without worker-log access.
    """
    client_id = str(uuid.uuid4())
    timer = NodeTimer(client_id, workflow)
    timer.start()
    try:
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
        timer.prompt_id = prompt_id

        started = time.time()
        deadline = started + max_wait_sec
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
                timing = {"nodes": timer.durations()}
                timing.update(_history_timing(status))
                return (
                    history[prompt_id].get("outputs", {}),
                    time.time() - started,
                    timing,
                )
            last_state = _queue_snapshot()
        # Stop the hung generation so it does not keep burning billed
        # time after this job has already failed.
        try:
            requests.post(f"{COMFY_BASE}/interrupt", timeout=10)
        except Exception:  # noqa: BLE001 - best effort only
            pass
        raise RuntimeError(
            f"Timed out after {max_wait_sec}s waiting for generation "
            f"(prompt_id={prompt_id}, last state: {last_state})"
        )
    finally:
        timer.stop()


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

    mode = str(job_input.get("mode", "stock")).lower()
    if mode not in ("stock", "turbo", "pih3"):
        raise ValueError("input.mode must be 'stock', 'turbo' or 'pih3'")

    # pih3-specific fields: required/allowed only in pih3 mode, so an
    # ambiguous payload fails before generation instead of silently
    # doing something other than what the caller asked.
    pih3_steps = None
    attention = None
    if mode == "pih3":
        if job_input.get("steps") is not None:
            raise ValueError(
                "input.steps must not be sent with mode='pih3'; "
                "use input.pih3_steps (2 or 4)"
            )
        if job_input.get("pih3_steps") is None:
            raise ValueError(
                "input.pih3_steps is required with mode='pih3' (2 or 4)"
            )
        try:
            pih3_steps = int(job_input["pih3_steps"])
        except (TypeError, ValueError):
            raise ValueError("input.pih3_steps must be 2 or 4")
        if pih3_steps not in ADAPTER_BY_STEPS:
            raise ValueError("input.pih3_steps must be 2 or 4")
        attention = str(job_input.get("attention", DEFAULT_ATTENTION)).lower()
        if attention not in ATTENTION_MODES:
            raise ValueError("input.attention must be 'sol' or 'dense'")
        if str(job_input.get("model_variant", "fl2va")).lower() != "fl2va":
            raise ValueError(
                "mode='pih3' is FL2VA-only; input.model_variant must be "
                "'fl2va' or omitted"
            )
        model_variant = "fl2va"
    else:
        if job_input.get("pih3_steps") is not None:
            raise ValueError(
                "input.pih3_steps is only valid with mode='pih3'"
            )
        if job_input.get("attention") is not None:
            raise ValueError(
                "input.attention is only valid with mode='pih3'"
            )
        model_variant = str(job_input.get("model_variant", "ref2va")).lower()
        if model_variant not in ("ref2va", "fl2va"):
            raise ValueError("input.model_variant must be 'ref2va' or 'fl2va'")

    ref_image_size = str(job_input.get("ref_image_size", "match")).lower()
    if ref_image_size not in ("match", "max"):
        raise ValueError("input.ref_image_size must be 'match' or 'max'")

    cleaned = {
        "image": job_input["image"],
        "prompt": str(job_input["prompt"]),
        "width": int(job_input.get("width", DEFAULT_WIDTH)),
        "height": int(job_input.get("height", DEFAULT_HEIGHT)),
        "duration": float(job_input.get("duration", DEFAULT_DURATION)),
        "mode": mode,
        "model_variant": model_variant,
        "ref_image_size": ref_image_size,
        "steps": int(job_input["steps"]) if job_input.get("steps") else None,
        "pih3_steps": pih3_steps,
        "attention": attention,
        "seed": int(job_input.get("seed", random.randint(0, 2**31 - 1))),
        "filename_prefix": f"video/h3_{uuid.uuid4().hex[:8]}",
        "unlocked_strength": _parse_lora_strength(
            job_input, "unlocked_strength", None
        ),
        "penis_helper_strength": _parse_lora_strength(
            job_input, "penis_helper_strength", None
        ),
        "vagina_strength": _parse_lora_strength(
            job_input, "vagina_strength", None
        ),
        "hmpussy_strength": _parse_lora_strength(
            job_input, "hmpussy_strength", None
        ),
        "hmpenis_strength": _parse_lora_strength(
            job_input, "hmpenis_strength", None
        ),
        "cumshot_strength": _parse_lora_strength(
            job_input, "cumshot_strength", None
        ),
        "deepthroat_strength": _parse_lora_strength(
            job_input, "deepthroat_strength", None
        ),
        "closeupbj_strength": _parse_lora_strength(
            job_input, "closeupbj_strength", None
        ),
        "mute": bool(job_input.get("mute", False)),
    }
    if cleaned["width"] <= 0 or cleaned["height"] <= 0:
        raise ValueError("width/height must be positive")
    if not (4.0 <= cleaned["duration"] <= 15.0):
        raise ValueError("duration must be between 4 and 15 seconds")
    return cleaned


def strip_audio(video_bytes: bytes) -> bytes:
    """Return the video with its audio track removed (stream copy, no
    re-encode), via PyAV — ComfyUI already depends on it (av>=17 in its
    requirements), so no extra package or binary is needed. Raises on
    any failure: a job that asked for mute must never silently return
    a video that still has audio."""
    import av  # local import: only needed on the mute path

    tag = uuid.uuid4().hex[:8]
    src_path = f"/tmp/mute_in_{tag}.mp4"
    out_path = f"/tmp/mute_out_{tag}.mp4"
    try:
        with open(src_path, "wb") as fh:
            fh.write(video_bytes)
        src = av.open(src_path)
        video_streams = [st for st in src.streams if st.type == "video"]
        if not video_streams:
            src.close()
            raise RuntimeError("mute: source video has no video stream")
        dst = av.open(out_path, "w", format="mp4")
        in_v = video_streams[0]
        out_v = dst.add_stream_from_template(in_v)
        for packet in src.demux(in_v):
            if packet.dts is None:
                continue
            packet.stream = out_v
            dst.mux(packet)
        dst.close()
        src.close()
        with open(out_path, "rb") as fh:
            muted = fh.read()
        chk = av.open(out_path)
        types = [st.type for st in chk.streams]
        chk.close()
        if "audio" in types:
            raise RuntimeError("mute: audio stream still present after remux")
        return muted
    finally:
        for path in (src_path, out_path):
            try:
                os.remove(path)
            except OSError:
                pass


def handler(job: dict) -> dict:
    job_input = job.get("input", {}) if isinstance(job, dict) else {}
    try:
        cleaned = validate_input(job_input)

        rejection = check_prompt_allowed(cleaned["prompt"])
        if rejection:
            return {"error": rejection}

        if cleaned["mute"]:
            try:
                import av  # noqa: F401
            except ImportError:
                return {
                    "error": "mute requested but PyAV (av) is not available "
                    "in this worker image"
                }

        comfy_wait_sec = wait_for_comfy()
        info = system_info()
        check_models_available(cleaned)
        image_bytes = base64.b64decode(cleaned["image"])
        image_name = upload_image(image_bytes, "input.png")

        workflow = patch_workflow(load_workflow(cleaned), cleaned, image_name)
        max_wait_sec = PIH3_MAX_WAIT_SEC if cleaned["mode"] == "pih3" else MAX_WAIT_SEC
        outputs, generation_sec, timing = queue_and_wait(workflow, max_wait_sec)

        filename = find_video(outputs, cleaned["filename_prefix"])
        if not filename:
            return {"error": f"No video output found in ComfyUI outputs: {outputs}"}

        video_bytes = download_video(filename)
        if cleaned["mute"]:
            video_bytes = strip_audio(video_bytes)
        size_mb = len(video_bytes) / (1024 * 1024)
        if size_mb > MAX_BASE64_VIDEO_MB:
            return {
                "error": (
                    f"Video is {size_mb:.1f} MB, too large to return as base64 "
                    f"(limit {MAX_BASE64_VIDEO_MB} MB)."
                ),
                "filename": filename,
            }

        timing_sec = {
            "comfy_ready_wait": round(comfy_wait_sec, 1),
            "generation": round(generation_sec, 1),
        }
        if "history_execution_sec" in timing:
            timing_sec["history_execution"] = timing["history_execution_sec"]

        result = {
            "video_base64": base64.b64encode(video_bytes).decode("utf-8"),
            "filename": filename,
            "seed": cleaned["seed"],
            "format": "mp4",
            "mode": cleaned["mode"],
            "model_variant": cleaned["model_variant"],
            "timing_sec": timing_sec,
            "node_timing_sec": timing.get("nodes", {}),
            "device": info["device"],
            "versions": info["versions"],
        }
        if cleaned["mode"] == "pih3":
            result["pih3_steps"] = cleaned["pih3_steps"]
            result["attention"] = cleaned["attention"]
            result["adapter"] = ADAPTER_BY_STEPS[cleaned["pih3_steps"]]
        return result
    except Exception as exc:  # Return a clean error instead of crashing the worker.
        return {"error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    if runpod is None:
        raise SystemExit("runpod package is not installed; see requirements.txt")
    runpod.serverless.start({"handler": handler})
