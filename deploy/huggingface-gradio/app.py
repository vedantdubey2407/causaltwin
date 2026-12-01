"""Hugging Face Space entry point (Gradio SDK; runs on the free ZeroGPU hardware).

The Space runs `python app.py`. This file fetches the `deploy` branch of the public GitHub repository
(main + the built dashboard), serves the CausalTwin API and dashboard on port 7860, and precomputes the default
demo for each scenario in a separate process (deterministic; only makes later page loads fast).

CausalTwin needs no GPU. ZeroGPU requires `import spaces` first and at least one @spaces.GPU function to exist,
so `_gpu_unused` is a placeholder that is never called. A tiny Gradio page is mounted at /gradio because ZeroGPU
Spaces must be Gradio apps; the dashboard itself is the React app at /.
"""
import spaces  # noqa: I001  must be imported first on ZeroGPU

import os
import subprocess
import sys
from pathlib import Path

import gradio as gr

REPO = "https://github.com/vedantdubey2407/causaltwin.git"
REF = os.environ.get("CAUSALTWIN_REF", "deploy")
SRC = Path(os.environ.get("CAUSALTWIN_SRC", Path.home() / "causaltwin"))


@spaces.GPU
def _gpu_unused():
    """Never called: CausalTwin runs on CPU. Exists only to satisfy the ZeroGPU start-up check."""
    return None


if not (SRC / "backend").exists():
    subprocess.run(["git", "clone", "--depth", "1", "--branch", REF, REPO, str(SRC)], check=True)

os.chdir(SRC)
os.environ.setdefault("CAUSALTWIN_CACHE_DIR", str(SRC / ".cache"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
sys.path.insert(0, str(SRC / "backend"))

# Separate process, so the precompute never evicts a visitor's session from the server's store.
subprocess.Popen([sys.executable, "-W", "ignore", "scripts/prewarm_demo.py"],
                 env={**os.environ, "PYTHONPATH": str(SRC / "backend")})

import uvicorn  # noqa: E402

from causaltwin.api.main import app  # noqa: E402

with gr.Blocks(title="CausalTwin") as info:
    gr.Markdown("# CausalTwin\nThe dashboard is at [/](/). API documentation: [/docs](/docs). "
                "Code: https://github.com/vedantdubey2407/causaltwin")
app = gr.mount_gradio_app(app, info, path="/gradio")

# Keep the dashboard's catch-all "/" mount last, so /gradio and the API routes are matched first.
dash = [r for r in app.router.routes if getattr(r, "name", "") == "dashboard"]
for r in dash:
    app.router.routes.remove(r)
    app.router.routes.append(r)

# Hugging Face tells Gradio apps where to listen via GRADIO_SERVER_NAME / GRADIO_SERVER_PORT (on ZeroGPU the
# platform may keep 7860 for itself), so use those first, exactly as gr.Blocks.launch() would.
host = os.environ.get("GRADIO_SERVER_NAME") or "0.0.0.0"
port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or 7860)
print("CausalTwin listening on", host, port, "| port env:",
      {k: v for k, v in os.environ.items() if "PORT" in k or "SERVER_NAME" in k}, flush=True)
uvicorn.run(app, host=host, port=port)
