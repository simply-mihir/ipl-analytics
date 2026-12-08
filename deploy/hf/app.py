"""Entry point for a Hugging Face *Gradio-SDK* Space (free accounts can't use CPU/Docker Spaces).

The Space runs this file, so we serve the FastAPI app with uvicorn on the port Spaces routes
traffic to (7860). The API lives at the root (``/docs``, ``/health``, ``/v1/...``).

Free accounts only get ZeroGPU hardware, whose startup check wants a Gradio app with at least one
``@spaces.GPU`` function. We mount a tiny placeholder Gradio page at ``/ui`` to satisfy it; its
function is a no-op that never asks for GPU time in practice.
"""
import os

import uvicorn

from src.api import app

try:  # `spaces` and `gradio` are pre-installed on Gradio-SDK Spaces; absent locally
    import gradio as gr
    import spaces

    @spaces.GPU
    def ping(text: str) -> str:
        return f"IPL Analytics API is up. Open /docs for the API. ({text})"

    demo = gr.Interface(ping, gr.Textbox(value="ok", label="Ping"), gr.Textbox(label="Status"),
                        title="IPL Analytics API", description="The API docs are at /docs.")
    app = gr.mount_gradio_app(app, demo, path="/ui")
except ImportError:
    pass

if __name__ == "__main__":
    import socket

    print("ENV", {k: v for k, v in os.environ.items() if "PORT" in k or "GRADIO" in k or "SPACE" in k}, flush=True)

    def _free(port: int) -> bool:
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) != 0

    preferred = [int(os.environ[k]) for k in ("GRADIO_SERVER_PORT", "PORT") if os.environ.get(k)] + [7860, 7861]
    print("PORT STATUS", {p: ("free" if _free(p) else "busy") for p in dict.fromkeys(preferred)}, flush=True)
    port = next((p for p in preferred if _free(p)), 7860)
    uvicorn.run(app, host="0.0.0.0", port=port)
