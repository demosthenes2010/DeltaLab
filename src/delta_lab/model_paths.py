"""Local HF-cache model snapshot paths used by P17 experiment scripts.

These are Windows-local snapshot paths for the 5 models shared across
Track C, Track D, and Track H scripts.  Cloud scripts (bmc_lite) use
HF downloads to /workspace/ and should NOT import from here.
"""
from __future__ import annotations

# Base instruct model
BASE_MODEL_PATH = (
    r"C:\Users\demos\.cache\huggingface\hub"
    r"\models--unsloth--Meta-Llama-3.1-8B-Instruct"
    r"\snapshots\a2856192dd7c25b842431f39c179a6c2c2f627d1"
)

# Donor models
OPENMATH2_PATH = (
    r"C:\Users\demos\.cache\huggingface\hub"
    r"\models--nvidia--OpenMath2-Llama3.1-8B"
    r"\snapshots\0f9db814ea4acd66485b9e6679b3e58df8663875"
)

TULU_PATH = (
    r"C:\Users\demos\.cache\huggingface\hub"
    r"\models--allenai--Llama-3.1-Tulu-3-8B"
    r"\snapshots\666943798adbde0b1aff34626007e26986a3c107"
)

DEEPSEEK_PATH = (
    r"C:\Users\demos\.cache\huggingface\hub"
    r"\models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B"
    r"\snapshots\6a6f4aa4197940add57724a7707d069478df56b1"
)

NEMOTRON_PATH = (
    r"C:\Users\demos\.cache\huggingface\hub"
    r"\models--nvidia--Llama-3.1-Nemotron-Nano-8B-v1"
    r"\snapshots\54641c1611fcff44fa4865626462445e0a153fc7"
)

# Convenience dict mapping short name -> path (matches script conventions)
MODELS = {
    "base": BASE_MODEL_PATH,
    "OpenMath2": OPENMATH2_PATH,
    "Tulu": TULU_PATH,
    "DeepSeek": DEEPSEEK_PATH,
    "Nemotron": NEMOTRON_PATH,
}

DONORS = [name for name in MODELS if name != "base"]

# Common vocab size for Llama-3.1-8B family (Tulu extends to 128264)
COMMON_VOCAB = 128256
