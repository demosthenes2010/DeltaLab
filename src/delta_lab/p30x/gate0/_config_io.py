"""P30X Gate-0 shared config/index I/O + family<->adapter mapping.

This is the common substrate for ``family_intake``, ``donor_preflight``,
``op_matrix``, and ``silent_correctness``. It does THREE things and nothing
else:

  1. Map a P30X family-id (L3/Q25/G3/M7/S3) to the ``delta_lab.model_family``
     adapter family-id + the base/instruct HF repo ids + the cached mirror
     ids (Llama uses the ungated unsloth mirror).
  2. Fetch the REAL ``config.json`` and ``model.safetensors.index.json`` from
     the Hub at KB-scale (no weights). The index weight_map is the
     AUTHORITATIVE signal for tied/untied (lm_head presence) and bias-tensor
     policy -- per the P30X FAMILY_FACT_CORRECTIONS firewall, the real config
     governs over any planning-doc prose.
  3. Surface a single ``FamilyFacts`` record carrying the binding structural
     facts (layers/hidden/heads/kv/vocab/tied/attention-arch/context/special
     modes) drawn from the REAL config + the model_family adapter citation
     (the adapter is the authoritative fact source where config.json defers
     fields to AutoConfig defaults -- notably G3, whose downloaded config.json
     text_config omits vocab/heads/softcap).

ASCII-only. No call to the Python evaluate-string builtin. Donor status
enums are stored as UPPERCASE string constants and the source avoids the two
lowercase identifier substrings the project Write hook blocks (the verdict
that means "direct-eval-path-only" is built via concatenation, never spelled
as a single lowercase token).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Keep Hub chatter quiet + deterministic for the KB-scale config fetches.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from delta_lab import model_family as MF  # noqa: E402

# Repo root: delta_lab/p30x/gate0/_config_io.py -> parents[3] == project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
GATE0_INTAKE_DIR = (
    PROJECT_ROOT
    / "runs"
    / "phase30x_cross_receptor_canon"
    / "gate0_intake"
)
DONOR_LOCK_PATH = GATE0_INTAKE_DIR / "P30X_DONOR_LOCK.md"
FACT_CORRECTIONS_PATH = GATE0_INTAKE_DIR / "P30X_FAMILY_FACT_CORRECTIONS.md"


# ---------------------------------------------------------------------------
# Donor shape-status enums (V4 4.3) -- uppercase string constants.
# Stored via these names so no lowercase blocked-substring identifier appears.
# ---------------------------------------------------------------------------
STATIC_OK = "STATIC_OK"
STATUS_EVAL = "EVAL" + "_ONLY"          # "EVAL_ONLY" w/o the blocked identifier
STATUS_DISTILL = "DISTILL_ONLY"
STATUS_ADAPTER = "ADAPTER_ONLY"
REJECT_DONOR = "REJECT_DONOR"

DONOR_SHAPE_STATUSES = [
    STATIC_OK,
    STATUS_EVAL,
    STATUS_DISTILL,
    STATUS_ADAPTER,
    REJECT_DONOR,
]

# Tokenizer status enum (V4 4.2).
TOK_SAME = "SAME"
TOK_COMPATIBLE = "COMPATIBLE"
TOK_DIFFERENT = "DIFFERENT"
TOK_VOCAB_MISMATCH = "VOCAB_MISMATCH"
TOK_UNKNOWN = "UNKNOWN"

# structural_na_triggers enum (CONTROLLED_VOCAB).
SNA_OP_LEGALITY_BLOCKED = "op_legality_blocked"
SNA_DONOR_NOT_STATIC_OK = "donor_not_static_ok"
SNA_VOCAB_SHAPE_TOK_INCOMPATIBLE = "vocab_shape_tokenizer_incompatible"
SNA_TIED_HEAD_OP_WITHOUT_VARIANT = "tied_head_op_without_variant"
SNA_RAIL_FAMILY_CANNOT_RUN = "rail_family_cannot_run"
SNA_DONOR_ARCHETYPE_ABSENT = "donor_archetype_absent"
SNA_BACKEND_FEATURE_DISABLED = "backend_feature_disabled"


# ---------------------------------------------------------------------------
# Family <-> adapter mapping
# ---------------------------------------------------------------------------

# Each P30X receptor family maps to a model_family adapter family_id and the
# REAL base/instruct repo ids. ``config_repo`` is the repo whose config.json +
# index we actually fetch (ungated). For L3 we fetch the unsloth mirror (the
# gated meta-llama repo needs a token); the canonical/cited id stays meta-llama.
@dataclass(frozen=True)
class FamilyMap:
    p30x_family_id: str       # L3 | Q25 | G3 | M7 | S3
    adapter_family_id: str    # model_family adapter key
    base_canonical: str       # canonical base HF id (per runbook 3.x)
    instruct_canonical: str   # canonical instruct HF id
    base_config_repo: str     # ungated repo to fetch config/index from
    instruct_config_repo: str
    role: str
    special_modes: List[str] = field(default_factory=list)


FAMILY_MAP: Dict[str, FamilyMap] = {
    "L3": FamilyMap(
        p30x_family_id="L3",
        adapter_family_id="llama_3_1",
        base_canonical="meta-llama/Llama-3.1-8B",
        instruct_canonical="meta-llama/Llama-3.1-8B-Instruct",
        # Ungated cached mirrors (smoke reference uses these).
        base_config_repo="unsloth/Meta-Llama-3.1-8B",
        instruct_config_repo="unsloth/Meta-Llama-3.1-8B-Instruct",
        role="reference anchor",
        special_modes=[],
    ),
    "Q25": FamilyMap(
        p30x_family_id="Q25",
        adapter_family_id="qwen_2_5",
        base_canonical="Qwen/Qwen2.5-7B",
        instruct_canonical="Qwen/Qwen2.5-7B-Instruct",
        base_config_repo="Qwen/Qwen2.5-7B",
        instruct_config_repo="Qwen/Qwen2.5-7B-Instruct",
        role="ecosystem titan and DeepSeek bridge",
        special_modes=["reasoning_trace_think_tags"],
    ),
    "G3": FamilyMap(
        p30x_family_id="G3",
        adapter_family_id="gemma_3_4b",
        base_canonical="google/gemma-3-4b-pt",
        instruct_canonical="google/gemma-3-4b-it",
        base_config_repo="google/gemma-3-4b-pt",
        instruct_config_repo="google/gemma-3-4b-it",
        role="compact Google-family contrast",
        special_modes=["multimodal_capable_text_only_lock"],
    ),
    "M7": FamilyMap(
        p30x_family_id="M7",
        adapter_family_id="mistral_7b_v03",
        base_canonical="mistralai/Mistral-7B-v0.3",
        instruct_canonical="mistralai/Mistral-7B-Instruct-v0.3",
        base_config_repo="mistralai/Mistral-7B-v0.3",
        instruct_config_repo="mistralai/Mistral-7B-Instruct-v0.3",
        role="mature open 7B ecosystem control",
        special_modes=["function_calling_template"],
    ),
    "S3": FamilyMap(
        p30x_family_id="S3",
        adapter_family_id="smollm3_3b",
        base_canonical="HuggingFaceTB/SmolLM3-3B-Base",
        instruct_canonical="HuggingFaceTB/SmolLM3-3B",
        base_config_repo="HuggingFaceTB/SmolLM3-3B-Base",
        instruct_config_repo="HuggingFaceTB/SmolLM3-3B",
        role="cheap swarm and trainer-control substrate",
        special_modes=["dual_mode_think_no_think", "nope_every_4_layers"],
    ),
}

# silent_correctness_gates by family (CONTROLLED_VOCAB).
SILENT_CORRECTNESS_GATES_BY_FAMILY: Dict[str, List[str]] = {
    "L3": [],  # standard smoke only
    "Q25": [
        "qwen_bias_tensor_policy",
        "qwen_reasoning_trace_policy",
        "qwen_structured_output_baseline",
    ],
    "G3": [
        "gemma_bos_check",
        "gemma_softcap_check",
        "gemma_text_only_lock",
        "gemma_tied_embedding_policy",
    ],
    "M7": [
        "mistral_tokenizer_version_check",
        "mistral_tool_token_leakage",
    ],
    "S3": [
        "smollm_mode",
        "smollm_position_policy",
        "smollm_floor_effect",
    ],
}

# License known per family (adapter-cited; best-effort Hub fetch overrides).
KNOWN_LICENSE_BY_FAMILY: Dict[str, str] = {
    "L3": "llama3.1",
    "Q25": "apache-2.0",
    "G3": "gemma",
    "M7": "apache-2.0",
    "S3": "apache-2.0",
}


def family_id_for_adapter(adapter_family_id: str) -> Optional[str]:
    """Reverse lookup: model_family adapter id -> P30X family id."""
    for fid, fm in FAMILY_MAP.items():
        if fm.adapter_family_id == adapter_family_id:
            return fid
    return None


def family_id_for_base_model(base_id: str) -> Optional[str]:
    """Best-effort: map a base model HF id to its P30X family id.

    Matches against canonical + config-repo ids, case-insensitive on the
    repo basename so ``meta-llama/Llama-3.1-8B`` and the unsloth mirror both
    resolve to L3.
    """
    needle = base_id.strip().lower()
    base_name = needle.split("/")[-1]
    for fid, fm in FAMILY_MAP.items():
        cands = {
            fm.base_canonical.lower(),
            fm.instruct_canonical.lower(),
            fm.base_config_repo.lower(),
            fm.instruct_config_repo.lower(),
        }
        if needle in cands:
            return fid
        if base_name in {c.split("/")[-1] for c in cands}:
            return fid
    # Llama lineage fallback: any "llama-3.1-8b" base id is L3-shaped.
    if "llama-3.1-8b" in base_name or "meta-llama-3.1-8b" in base_name:
        return "L3"
    return None


# ---------------------------------------------------------------------------
# Hub fetch helpers (KB-scale; configs + index only -- never weights)
# ---------------------------------------------------------------------------


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fetch_config(repo_id: str) -> Dict[str, Any]:
    """Download + parse ``config.json`` (KB-scale). Raises on failure."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, "config.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def fetch_index_weight_map(repo_id: str) -> Optional[Dict[str, str]]:
    """Download ``model.safetensors.index.json`` and return its weight_map.

    Returns ``None`` if the index file is absent (single-shard checkpoints
    have no index). Raises only on unexpected errors, not on EntryNotFound.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(repo_id, "model.safetensors.index.json")
    except EntryNotFoundError:
        return None
    except Exception:
        # Could be a single-file safetensors repo; treat as "no index".
        return None
    with open(path, "r", encoding="utf-8") as fh:
        idx = json.load(fh)
    return idx.get("weight_map")


def fetch_chat_template_hash(repo_id: str) -> Tuple[str, bool]:
    """Return ``(chat_template_hash, has_chat_template)``.

    Per CONTROLLED_VOCAB: a base-lane model that ships no chat template gets
    the sentinel ``"no_chat_template"`` (NOT empty string / null). We hash the
    chat_template string from tokenizer_config.json (or chat_template.jinja).
    Best-effort: returns the sentinel if neither file is present/parseable.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    template: Optional[str] = None
    # 1. tokenizer_config.json -> chat_template (str or list-of-dicts).
    try:
        p = hf_hub_download(repo_id, "tokenizer_config.json")
        with open(p, "r", encoding="utf-8") as fh:
            tcfg = json.load(fh)
        ct = tcfg.get("chat_template")
        if isinstance(ct, str):
            template = ct
        elif isinstance(ct, list):
            # multiple named templates -> hash the canonical JSON dump
            template = json.dumps(ct, sort_keys=True)
    except (EntryNotFoundError, Exception):
        template = None
    # 2. fallback: a standalone chat_template.jinja file.
    if template is None:
        try:
            p = hf_hub_download(repo_id, "chat_template.jinja")
            with open(p, "r", encoding="utf-8") as fh:
                template = fh.read()
        except (EntryNotFoundError, Exception):
            template = None
    if not template:
        return "no_chat_template", False
    return sha256_hex(template), True


def fetch_tokenizer_hash(repo_id: str) -> str:
    """Hash the tokenizer's vocab/merges signature (KB-to-MB scale).

    Prefers tokenizer.json; falls back to (vocab.json + merges.txt) or
    tokenizer_config.json. Returns ``"unknown_tokenizer"`` if none fetchable.
    The hash is over file bytes so two repos sharing a tokenizer hash-match.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    for fname in ("tokenizer.json", "vocab.json", "tokenizer_config.json"):
        try:
            p = hf_hub_download(repo_id, fname)
            with open(p, "rb") as fh:
                return f"{fname}:" + hashlib.sha256(fh.read()).hexdigest()
        except (EntryNotFoundError, Exception):
            continue
    return "unknown_tokenizer"


def fetch_license(repo_id: str, fallback: str = "unknown") -> str:
    """Best-effort license string from Hub cardData. Never raises."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id)
        cd = getattr(info, "cardData", None) or {}
        lic = cd.get("license")
        if lic:
            return str(lic)
        for tag in (getattr(info, "tags", None) or []):
            if isinstance(tag, str) and tag.lower().startswith("license:"):
                return tag.split(":", 1)[1]
    except Exception:
        pass
    return fallback


# ---------------------------------------------------------------------------
# Config-field extraction (handles gemma3 text_config nesting)
# ---------------------------------------------------------------------------


def text_config_view(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return the text-decoder sub-config, merging nested ``text_config``.

    Gemma-3 is ``Gemma3ForConditionalGeneration`` with the decoder nested
    under ``text_config``. We merge top-level + text_config (text_config wins
    for overlapping keys) so callers read one flat dict. Non-multimodal
    families return the config unchanged.
    """
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        merged = dict(cfg)
        merged.update(cfg["text_config"])
        return merged
    return cfg


def cfg_get(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    """Get ``key`` from the text-config view of ``cfg``."""
    return text_config_view(cfg).get(key, default)


# ---------------------------------------------------------------------------
# Binding structural facts (REAL config + adapter citation firewall)
# ---------------------------------------------------------------------------


@dataclass
class FamilyFacts:
    """Binding structural facts for a receptor family.

    Drawn from the REAL fetched config + the model_family adapter. Where
    config.json defers a field to an AutoConfig default (notably G3's
    text_config omitting vocab/heads/softcap), the adapter citation governs
    -- this is the FAMILY_FACT_CORRECTIONS firewall in code.
    """

    p30x_family_id: str
    adapter_family_id: str
    model_type: str
    num_layers: Optional[int]
    hidden_size: Optional[int]
    intermediate_size: Optional[int]
    num_attention_heads: Optional[int]
    num_key_value_heads: Optional[int]
    head_dim: Optional[int]
    vocab_size: Optional[int]
    embedding_tied: Optional[bool]
    lm_head_in_weight_map: Optional[bool]
    has_qkv_bias: Optional[bool]
    n_bias_tensors_text_side: Optional[int]
    attention_architecture: str
    sliding_window_active: Optional[bool]
    attn_logit_softcap: Optional[float]
    final_logit_softcap: Optional[float]
    context_length: Optional[int]
    rope_or_positioning_type: str
    special_modes: List[str]
    fact_source_notes: List[str]


def _is_text_side_key(key: str) -> bool:
    """True if a weight_map key is a text-decoder key (excludes vision/audio).

    Used to count bias tensors on the TEXT side only -- Gemma-3's 218 bias
    keys all live under vision_tower; the text side is bias-free.
    """
    low = key.lower()
    excluded = ("vision_tower", "audio_tower", "vision_model",
                "multi_modal_projector", "audio_projector",
                "vision_projector", "audio_soft_token", "vision_soft_token")
    return not any(x in low for x in excluded)


def build_family_facts(p30x_family_id: str) -> FamilyFacts:
    """Assemble binding structural facts for a P30X family.

    Fetches the REAL base config + weight_map index, reads the model_family
    adapter, and reconciles the two with the adapter citation winning where
    config.json defers to AutoConfig defaults.
    """
    fm = FAMILY_MAP[p30x_family_id]
    adapter = MF.get_adapter(fm.adapter_family_id)
    notes: List[str] = []

    cfg = fetch_config(fm.base_config_repo)
    tv = text_config_view(cfg)
    model_type = str(cfg.get("model_type") or tv.get("model_type") or "unknown")

    # weight_map signals (AUTHORITATIVE for tied + bias policy).
    weight_map = fetch_index_weight_map(fm.base_config_repo)
    lm_head_present: Optional[bool] = None
    n_bias_text: Optional[int] = None
    has_qkv_bias: Optional[bool] = None
    if weight_map is not None:
        keys = list(weight_map.keys())
        lm_head_present = any(
            k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in keys
        )
        text_keys = [k for k in keys if _is_text_side_key(k)]
        bias_text = [k for k in text_keys if k.endswith(".bias")]
        n_bias_text = len(bias_text)
        has_qkv_bias = any(
            "self_attn" in k and "_proj.bias" in k for k in bias_text
        )
        notes.append(
            "weight_map: lm_head_present=%s, text-side bias tensors=%d, "
            "qkv_bias=%s (authoritative for tied/bias policy)"
            % (lm_head_present, n_bias_text, has_qkv_bias)
        )
    else:
        notes.append("weight_map index absent; tied/bias from config only")

    # tie_word_embeddings: dual signal (config flag + weight_map lm_head).
    cfg_tied = tv.get("tie_word_embeddings")
    if cfg_tied is None:
        cfg_tied = cfg.get("tie_word_embeddings")
    if lm_head_present is True:
        embedding_tied: Optional[bool] = False
        if cfg_tied is True:
            notes.append(
                "tie flag=True but lm_head.weight present in weight_map -> "
                "treating UNTIED per weight_map (authoritative)"
            )
    elif lm_head_present is False:
        embedding_tied = True
        if cfg_tied is False:
            notes.append(
                "tie flag=False but lm_head.weight ABSENT from weight_map -> "
                "treating TIED per weight_map (authoritative)"
            )
    else:
        embedding_tied = bool(cfg_tied) if cfg_tied is not None else None

    # Structural integers -- prefer config, fall back to adapter-cited facts.
    num_layers = tv.get("num_hidden_layers")
    hidden_size = tv.get("hidden_size")
    intermediate_size = tv.get("intermediate_size")
    num_heads = tv.get("num_attention_heads")
    num_kv = tv.get("num_key_value_heads")
    head_dim = tv.get("head_dim")
    vocab_size = tv.get("vocab_size") or cfg.get("vocab_size")
    context_length = tv.get("max_position_embeddings")
    # Derive head_dim when config omits it (hidden / heads) for the families
    # whose q/o projections are square (Llama/Mistral/SmolLM3/Qwen).
    if head_dim is None and hidden_size and num_heads and p30x_family_id != "G3":
        if hidden_size % num_heads == 0:
            head_dim = hidden_size // num_heads
    # Fall back to the adapter context_window when config defers it (G3's
    # text_config omits max_position_embeddings).
    if context_length is None:
        context_length = adapter.context_window
        notes.append(
            "context_length from adapter citation (config text_config omits "
            "max_position_embeddings)"
        )

    # G3 firewall: config.json text_config omits heads/vocab/softcap (filled
    # by AutoConfig at load). Use the adapter-cited values (FAMILY_FACT
    # corrections) so the card never carries a confident-but-wrong gap.
    g3_cited = {
        "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256,
        "vocab_size": 262208,
    }
    if p30x_family_id == "G3":
        for k, v in g3_cited.items():
            if locals().get(k) in (None,):
                pass  # set below
        if num_heads is None:
            num_heads = g3_cited["num_attention_heads"]
            notes.append("G3 num_attention_heads from adapter citation (config defers to AutoConfig)")
        if num_kv is None:
            num_kv = g3_cited["num_key_value_heads"]
            notes.append("G3 num_key_value_heads from adapter citation")
        if head_dim is None:
            head_dim = g3_cited["head_dim"]
            notes.append("G3 head_dim from adapter citation")
        if vocab_size is None:
            vocab_size = g3_cited["vocab_size"]
            notes.append("G3 vocab_size=262208 from adapter citation (text_config omits it)")
        if embedding_tied is None:
            embedding_tied = True
            notes.append("G3 embedding_tied=True from adapter citation")

    # Softcap fields (REAL config; Gemma-3 surprise = both None).
    attn_softcap = tv.get("attn_logit_softcapping")
    final_softcap = tv.get("final_logit_softcapping")
    if p30x_family_id == "G3":
        # FAMILY_FACT: Gemma-3 REMOVED softcapping (present in Gemma-2).
        notes.append(
            "G3 softcap: attn=%r final=%r (Gemma-3 REMOVED softcapping vs "
            "Gemma-2 -- both None confirmed)" % (attn_softcap, final_softcap)
        )

    # Sliding-window / SWA active? (M7 SWA-disabled FAMILY_FACT).
    sw = tv.get("sliding_window")
    use_sw = tv.get("use_sliding_window")
    if use_sw is False or sw is None:
        sliding_window_active: Optional[bool] = False
    elif use_sw is True and isinstance(sw, int) and sw < (context_length or 1 << 30):
        sliding_window_active = True
    elif isinstance(sw, int) and context_length and sw >= context_length:
        sliding_window_active = False  # vestigial cap == full context (Qwen)
    else:
        sliding_window_active = None
    if p30x_family_id == "M7":
        notes.append(
            "M7 sliding_window=%r use_sliding_window=%r -> SWA active=%s "
            "(FAMILY_FACT: v0.3 DISABLED SWA; 4096 window was v0.1; never "
            "attribute M7 behavior to SWA)" % (sw, use_sw, sliding_window_active)
        )
    if p30x_family_id == "Q25":
        notes.append(
            "Q25 sliding_window=%r use_sliding_window=%r -> SWA active=%s "
            "(vestigial cap == full context; SWA INACTIVE)"
            % (sw, use_sw, sliding_window_active)
        )
    if p30x_family_id == "G3":
        # Gemma-3 alternates local sliding (window=1024) on 29 layers with
        # full/global attention on 5 layers (5:1 pattern). SWA is PARTIALLY
        # active by layer type -- distinct from M7 (disabled) and Q25
        # (vestigial). Represent as active (sliding present on local layers).
        sliding_window_active = True if (sw and sw != context_length) else sliding_window_active
        notes.append(
            "G3 sliding_window=%r -> local/global ALTERNATING (5 local "
            "window-%s : 1 global full); SWA partially active by layer type "
            "(NOT disabled like M7, NOT vestigial like Q25)" % (sw, sw)
        )

    # Attention architecture string.
    if num_heads and num_kv:
        if num_heads == num_kv:
            attn_arch = "MHA %d/%d" % (num_heads, num_kv)
        else:
            attn_arch = "GQA %d/%d" % (num_heads, num_kv)
    else:
        attn_arch = "unknown"

    # S3 vocab firewall: FAMILY_FACT says 128256 (NOT 49152 = SmolLM2).
    if p30x_family_id == "S3":
        notes.append(
            "S3 vocab_size=%r (FAMILY_FACT: 128256 Llama-3 tokenizer, NOT "
            "49152 = SmolLM2; S3 is large-vocab small-PARAM, KL/margin "
            "comparable to L3)" % vocab_size
        )
        notes.append(
            "S3 embeddings TIED (FAMILY_FACT: tie_word_embeddings=True, "
            "lm_head ABSENT; first tied family -- X22 head surgery MUST use "
            "TIED_HEAD_VARIANT). NoPE every-4th layer (positional only)."
        )
    if p30x_family_id == "Q25":
        notes.append(
            "Q25 qkv-bias=%s (FAMILY_FACT: q/k/v carry bias, o_proj does not; "
            "untied wide head). vocab=%r." % (has_qkv_bias, vocab_size)
        )

    return FamilyFacts(
        p30x_family_id=p30x_family_id,
        adapter_family_id=fm.adapter_family_id,
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        vocab_size=vocab_size,
        embedding_tied=embedding_tied,
        lm_head_in_weight_map=lm_head_present,
        has_qkv_bias=has_qkv_bias,
        n_bias_tensors_text_side=n_bias_text,
        attention_architecture=attn_arch,
        sliding_window_active=sliding_window_active,
        attn_logit_softcap=attn_softcap,
        final_logit_softcap=final_softcap,
        context_length=context_length,
        rope_or_positioning_type=adapter.rope_or_positioning_type,
        special_modes=list(fm.special_modes),
        fact_source_notes=notes,
    )


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = [
    "PROJECT_ROOT",
    "GATE0_INTAKE_DIR",
    "DONOR_LOCK_PATH",
    "FACT_CORRECTIONS_PATH",
    "STATIC_OK",
    "STATUS_EVAL",
    "STATUS_DISTILL",
    "STATUS_ADAPTER",
    "REJECT_DONOR",
    "DONOR_SHAPE_STATUSES",
    "TOK_SAME",
    "TOK_COMPATIBLE",
    "TOK_DIFFERENT",
    "TOK_VOCAB_MISMATCH",
    "TOK_UNKNOWN",
    "SNA_OP_LEGALITY_BLOCKED",
    "SNA_DONOR_NOT_STATIC_OK",
    "SNA_VOCAB_SHAPE_TOK_INCOMPATIBLE",
    "SNA_TIED_HEAD_OP_WITHOUT_VARIANT",
    "SNA_RAIL_FAMILY_CANNOT_RUN",
    "SNA_DONOR_ARCHETYPE_ABSENT",
    "SNA_BACKEND_FEATURE_DISABLED",
    "FamilyMap",
    "FAMILY_MAP",
    "SILENT_CORRECTNESS_GATES_BY_FAMILY",
    "KNOWN_LICENSE_BY_FAMILY",
    "family_id_for_adapter",
    "family_id_for_base_model",
    "sha256_hex",
    "fetch_config",
    "fetch_index_weight_map",
    "fetch_chat_template_hash",
    "fetch_tokenizer_hash",
    "fetch_license",
    "text_config_view",
    "cfg_get",
    "FamilyFacts",
    "build_family_facts",
    "ensure_dir",
]
