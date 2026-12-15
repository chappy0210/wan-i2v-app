# Change notice (MiniMax H3 Community License, Section III.2)

This image was assembled by the image owner for personal use. The
bundled MiniMax H3 Model Derivative weight files listed in NOTICE are
**unmodified** copies of the files published by their source
repositories (verified by byte size and SHA-256 at build time).

Files created or modified by the image owner in this image:

- `handler.py` — RunPod Serverless handler (original code). Adds a
  `mode: "pih3"` path that drives the pi-H3 adapters through ComfyUI;
  stock/turbo behavior is unchanged from the previous worker version.
- `workflow/minimax_h3_pih3_api.json`,
  `workflow/minimax_h3_pih3_sol_api.json` — ComfyUI API-format
  workflows derived from the official pi-H3 1.5 DWD workflow
  (Lakonik/ComfyUI-piFlow), with the owner's optional LoRA chain
  inserted between the adapter node and the SigmaShift node.
- `workflow/minimax_h3_i2v_api_stock.json`,
  `workflow/minimax_h3_i2v_api_turbo.json`,
  `workflow/minimax_h3_r2v_api_stock.json`,
  `workflow/minimax_h3_r2v_api_turbo.json` — ComfyUI API-format
  workflows derived from the official MiniMax H3 templates, with
  optional LoRA loader nodes inserted (unchanged from worker v14).
- `Dockerfile`, `start.sh`, `requirements.txt` — image assembly:
  ComfyUI v0.45.0, ComfyUI-piFlow (Apache-2.0) at a pinned commit,
  PyTorch 2.9.1+cu130, and the weight files above downloaded at build
  time into `/app/baked_loras`.

No MiniMax H3 base-model weights are included in this image; they are
supplied at runtime by the hosting platform's model cache.
