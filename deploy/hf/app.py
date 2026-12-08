"""Entry point for a Hugging Face *Gradio-SDK* Space (the Docker SDK is paid-only).

The Space simply runs this file, so we serve the FastAPI app with uvicorn on the port
Spaces routes traffic to (7860). Gradio itself is not used.
"""
import os

import uvicorn

from src.api import app  # noqa: F401  (imported so uvicorn can serve it)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
