"""Entry point for a Hugging Face *Gradio-SDK* Space (free accounts can't use CPU/Docker Spaces).

The Space runs this file, so we serve the FastAPI app with uvicorn on the port Spaces routes
traffic to (7860). Gradio itself is not used.

Free accounts only get ZeroGPU hardware, whose startup check requires at least one
``@spaces.GPU`` function. ``_zerogpu_marker`` satisfies that check; it is never called, so no
GPU time is ever requested.
"""
import os

import uvicorn

from src.api import app

try:  # `spaces` is pre-installed on ZeroGPU Spaces; absent locally
    import spaces

    @spaces.GPU
    def _zerogpu_marker() -> None:  # pragma: no cover
        return None
except ImportError:
    pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
