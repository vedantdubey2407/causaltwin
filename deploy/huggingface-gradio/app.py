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
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

# Gradio's server-side rendering starts a separate Node.js server, which on Hugging Face took port 7860.
# The Gradio page here is a stub, so turn SSR off before Gradio reads the setting.
os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr  # noqa: E402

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

import uvicorn  # noqa: E402

from causaltwin.api.main import app  # noqa: E402

with gr.Blocks(title="CausalTwin") as info:
    gr.Markdown("# CausalTwin\nThe dashboard is at [/](/). API documentation: [/docs](/docs). "
                "Code: https://github.com/vedantdubey2407/causaltwin")
app = gr.mount_gradio_app(app, info, path="/gradio", ssr_mode=False)

# Keep the dashboard's catch-all "/" mount last, so /gradio and the API routes are matched first.
dash = [r for r in app.router.routes if getattr(r, "name", "") == "dashboard"]
for r in dash:
    app.router.routes.remove(r)
    app.router.routes.append(r)



def port_owners(port: int) -> list[str]:
    """Which processes listen on `port` (from /proc), for the log if binding fails."""
    hexport = f":{port:04X}"
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in Path(table).read_text().splitlines()[1:]:
                f = line.split()
                if f[1].endswith(hexport) and f[3] == "0A":      # 0A = LISTEN
                    inodes.add(f[9])
        except OSError:
            pass
    owners = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / "fd").iterdir():
                if any(os.readlink(fd) == f"socket:[{i}]" for i in inodes):
                    cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
                    owners.append(f"pid {proc.name}: {cmd}")
                    break
        except OSError:
            pass
    return owners or ([f"unknown owner (socket inodes {sorted(inodes)})"] if inodes else [])


def start_prewarm_when_serving(port: int):
    """Precompute the default demo in a separate process (so it never evicts a visitor's session), started only
    once this server is listening."""
    for _ in range(600):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.5)
    subprocess.Popen([sys.executable, "-W", "ignore", "scripts/prewarm_demo.py"],
                     env={**os.environ, "PYTHONPATH": str(SRC / "backend")})


# Hugging Face tells Gradio apps where to listen via GRADIO_SERVER_NAME / GRADIO_SERVER_PORT.
host = os.environ.get("GRADIO_SERVER_NAME") or "0.0.0.0"
port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or 7860)
busy = port_owners(port)
print(f"CausalTwin pid {os.getpid()} will listen on {host}:{port};",
      f"already listening there: {busy}" if busy else "port is free", flush=True)
threading.Thread(target=start_prewarm_when_serving, args=(port,), daemon=True).start()
try:
    uvicorn.run(app, host=host, port=port)
finally:
    # If the server stops (e.g. port busy), exit for real so the Space shows an error instead of hanging.
    print("CausalTwin server stopped; exiting.", flush=True)
    os._exit(3)
