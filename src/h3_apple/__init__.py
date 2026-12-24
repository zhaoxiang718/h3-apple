"""H3 Apple: image references and a prompt to synchronized video and audio."""

from .api import DownloadApprovalRequired, GenerationRequest, GenerationResult, generate, resolve

from .upscale import upscale, UpscaleResult
from .turbo import TurboSession

__version__ = "0.10.0"
__all__ = ["generate", "resolve", "upscale", "GenerationRequest", "GenerationResult",
           "UpscaleResult", "DownloadApprovalRequired", "TurboSession"]
