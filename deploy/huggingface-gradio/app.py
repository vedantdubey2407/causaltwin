"""Hugging Face Space entry point (Gradio SDK, free CPU hardware).

The Space only runs `python app.py`. This file fetches the `deploy` branch of the public GitHub repository
(main + the built dashboard), starts the CausalTwin server on port 7860, and precomputes the default demo for
each scenario in a separate process (deterministic; only makes later page loads fast).
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/vedantdubey2407/causaltwin.git"
REF = os.environ.get("CAUSALTWIN_REF", "deploy")
SRC = Path(os.environ.get("CAUSALTWIN_SRC", Path.home() / "causaltwin"))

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

uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
