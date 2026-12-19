"""l4-engine: bare-metal zero-PyTorch CUDA sm_89 inference engine for Qwen4-35B-A3B on Google Colab L4."""
from ._l4_engine import (
    Qwen4Runner,
    RunnerOptions,
    SamplingParams,
    StepTiming,
    build_info,
    is_remote_model_source,
    resolve_remote_base_url,
)
from .engine import DEFAULT_DFLASH2_REPO, DEFAULT_MODEL_REPO, EngineConfig, GenerationResult, Qwen4Engine
from .server import create_server, serve, serve_in_background
from .tokenizer import Qwen4Tokenizer, StreamingDetokenizer, split_thinking

__version__ = "0.3.1"

__all__ = [
    "DEFAULT_DFLASH2_REPO",
    "DEFAULT_MODEL_REPO",
    "EngineConfig",
    "GenerationResult",
    "Qwen4Engine",
    "Qwen4Runner",
    "Qwen4Tokenizer",
    "RunnerOptions",
    "SamplingParams",
    "StepTiming",
    "StreamingDetokenizer",
    "__version__",
    "build_info",
    "create_server",
    "is_remote_model_source",
    "resolve_remote_base_url",
    "serve",
    "serve_in_background",
    "split_thinking",
]
