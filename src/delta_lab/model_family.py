"""Model-family adapter interface (P13 T0-E).

Decouples the Delta Lab harness from Llama-3.1-specific tensor-name
assumptions so the same machinery can drive OLMo 3, Gemma 4, Nemotron,
and other decoder-only transformer families. This is the prerequisite
for the T1 (Architecture Generalization Gauntlet) experiments.

Design principles
-----------------
1. **Additive only.** This module does not modify ``schemas.py`` or any
   other existing module. It is opt-in — code that already hard-codes
   Llama tensor names continues to work because
   ``LLAMA_3_1_8B_ADAPTER.tensor_class_map`` mirrors
   ``schemas.LLAMA_TENSOR_CLASS_MAP`` + ``schemas.LLAMA_LAYER_PATTERNS``
   exactly.

2. **Byte-equivalence on Llama is provable by enumeration.** The
   ``test_llama_byte_equivalence`` test in
   ``tests/test_model_family_adapter.py`` enumerates every
   ``TensorClass`` value across multiple layers and asserts the adapter
   classification matches ``schemas.classify_tensor`` exactly. This is
   the load-bearing safety check.

3. **Substring matching for Llama, regex for the new families.** The
   spec asks for regex patterns. Existing ``classify_tensor`` uses
   ``if pattern in name`` (substring). To preserve byte-equivalence on
   Llama we keep substring semantics for that family
   (``regex_mode=False``). Other families use compiled regex patterns
   (``regex_mode=True``) so we can encode tighter rules where needed.
   The mode is per-adapter, not per-pattern.

4. **Two classify entry points: ``classify_tensor`` (str) and
   ``classify_tensor_with_layer`` ((str, int)).** The base function
   returns just the class string; the ``_with_layer`` variant returns
   ``(class, layer_index)`` mirroring the tuple-returning
   ``schemas.classify_tensor``. The latter is the integration point
   for ``sensitivity.py`` / ``pd_signals.py`` / ``merge_methods.py`` /
   ``donor_advantage.py`` whose existing call sites consume a
   ``(TensorClass, int)`` tuple. ``schemas.classify_tensor`` itself is
   left untouched (Llama-pinned, byte-stable for the existing
   harness); cross-module re-routing through ``detect_family`` +
   ``classify_tensor_with_layer`` is the R13+ follow-up.

5. **Nemotron is treated as Llama-derived by default.** Nemotron Nano
   9B v2 inherits Llama tensor naming. Per P13 §5.1 ("Nemotron is
   valuable, but do not let it fake architecture diversity") the
   adapter's ``lineage_confidence`` is set low (0.30) so the
   architecture-diversity guard in T1 can refuse to count Nemotron as
   a non-Llama datapoint.

6. **OLMo 3 / Gemma 4 are flagged ``shape_compatibility_status=
   "untested"``.** Their tensor naming is encoded from public sources
   (HF repos / model cards) but not verified against a state-dict
   load in this PR. Subsequent integration runs will graduate the
   status to "verified" or "incompatible".

Sources
-------
- Llama-3.1: HF ``meta-llama/Llama-3.1-8B-Instruct`` config + matches
  the assumptions baked into ``schemas.classify_tensor``.
- OLMo 3 7B: AllenAI HF ``allenai/Olmo-3-1025-7B`` family (note the
  lowercase 'l' and date suffix; ``allenai/OLMo-3-7B`` is a 401
  redirect). OLMo 2 used fused ``att_proj`` +
  ``ff_proj1/ff_proj2/ff_out``; OLMo 3 ships with HF-Llama-style
  split QKV in ``self_attn.{q,k,v,o}_proj`` and Llama-style MLP
  names PLUS Gemma-style FFN-side ``post_feedforward_layernorm``
  weights (32 of them, one per layer). The OLMo 3 family is a
  Llama-Gemma hybrid in tensor-naming space, not a Llama clone.
  Status graduated to ``"verified"`` after T1-0 OLMO3-LOCAL-DRYRUN-001
  (2026-05-04) loaded the full 14.6 GB state-dict on local RTX 5090
  and confirmed all 355 tensors classify cleanly post-fix.
- Gemma 4 (effective-4B "E4B"): Google HF ``google/gemma-4-e4b``
  family. Uses Llama-style split QKV but adds ``input_layernorm``,
  ``post_attention_layernorm``, ``pre_feedforward_layernorm``, and
  ``post_feedforward_layernorm``. Modality flags ``["text"]`` for the
  text-only checkpoint (E4B is text). Vision-paired variants are out
  of scope for this PR.
- Nemotron Nano 9B v2: NVIDIA HF ``nvidia/Nemotron-Nano-9B-v2``.
  Llama-3-derivative architecture; tensor naming inherits from
  Llama-3.

R13+ follow-ups (do NOT make in this PR)
----------------------------------------
- Wire ``detect_family()`` into ``sensitivity.py`` and
  ``pd_signals.py`` so layer-index extraction is family-aware.
  Currently those modules call ``schemas.classify_tensor`` which is
  Llama-pinned. Cross-module observation: the
  ``(TensorClass, layer_index)`` tuple is the integration friction
  T1 will hit first.
- Promote OLMo 3 / Gemma 4 from "untested" to "verified" by loading
  one shard of each base model and asserting the regex patterns
  cover ≥99% of the keys.
- Add ``compatibility_card`` exporters for the modification-manifest
  schema so the adapter family-id propagates into the registry.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Adapter dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFamilyAdapter:
    """Static description of a model family's tensor-naming convention.

    Frozen so adapters can be safely cached as module-level constants.
    Lists/dicts are stored via ``field(default_factory=...)`` patterns
    elsewhere; here they are passed in at construction time and kept
    as-is (the caller is responsible for not mutating them).

    Attributes
    ----------
    family_id
        Stable string id, e.g. ``"llama_3_1"``, ``"olmo_3"``,
        ``"gemma_4"``, ``"nemotron"``.
    architecture_id
        High-level architecture class, e.g.
        ``"decoder_only_transformer"``, ``"moe"``.
    base_model_id
        HF repo path for the base (pre-instruct) checkpoint.
    instruct_model_id_or_donor_id
        Paired instruct / donor model HF repo path. ``None`` if the
        family ships a single checkpoint.
    tensor_class_map
        Map from a regex (or substring, depending on ``regex_mode``)
        pattern to a class-name string. Class names are aligned with
        ``schemas.TensorClass`` values where possible
        (``"embed_tokens"``, ``"lm_head"``, ``"attention_q_proj"``,
        ...). Patterns are scanned in dict-iteration order.
    embedding_tensors
        Patterns that match the input embedding tensor(s). Members of
        ``tensor_class_map`` with class ``"embed_tokens"``.
    lm_head_tensors
        Patterns that match the output unembedding head.
    attention_qkv_tensors
        Patterns that match query/key/value projections (split or
        fused).
    attention_o_tensors
        Patterns for the attention output projection.
    mlp_tensors
        Patterns for MLP up/down/gate projections.
    norm_tensors
        Patterns for layer-norms / RMS-norms.
    rope_or_positioning_type
        ``"rope_v1"`` (Llama-style RoPE), ``"rope_yarn"``,
        ``"rope_llama3"``, ``"alibi"``, ``"absolute"``.
    context_window
        Maximum native context window the family was trained on.
    modality_flags
        Modalities supported, e.g. ``["text"]`` or
        ``["text", "vision"]``. Used by the harness to skip
        modality-incompatible donor pairings.
    shape_compatibility_status
        ``"verified"`` (loaded a state-dict and confirmed shapes /
        names), ``"untested"`` (encoded from a public spec but not
        loaded), or ``"incompatible"`` (known to break the harness).
    lineage_confidence
        ``0.0``-``1.0`` confidence that the family genuinely sits in
        a different architecture lineage from Llama-3. Used by T1 to
        guard against "fake architecture diversity" — e.g. Nemotron
        Nano inherits from Llama-3 and gets ``0.30``.
    regex_mode
        If ``True``, ``tensor_class_map`` keys are interpreted as
        regular expressions (matched with ``re.search``). If
        ``False``, they are substrings (``if pattern in name``,
        matching ``schemas.classify_tensor`` semantics). Default
        ``True`` for new families; ``False`` for the Llama adapter to
        guarantee byte-equivalence.
    citation
        Free-form citation for the source of the tensor naming. HF
        repo URL or paper preferred so future-me can verify.
    """

    family_id: str
    architecture_id: str
    base_model_id: str
    instruct_model_id_or_donor_id: Optional[str]
    tensor_class_map: Dict[str, str]
    embedding_tensors: List[str]
    lm_head_tensors: List[str]
    attention_qkv_tensors: List[str]
    attention_o_tensors: List[str]
    mlp_tensors: List[str]
    norm_tensors: List[str]
    rope_or_positioning_type: str
    context_window: int
    modality_flags: List[str]
    shape_compatibility_status: str  # "verified" | "untested" | "incompatible"
    lineage_confidence: float
    regex_mode: bool = True
    citation: str = ""


# ---------------------------------------------------------------------------
# Llama-3.1 adapter — byte-equivalent to schemas.classify_tensor
# ---------------------------------------------------------------------------

# These mirror schemas.LLAMA_TENSOR_CLASS_MAP + LLAMA_LAYER_PATTERNS so
# the adapter's classify_tensor() returns the same class string that
# schemas.classify_tensor() returns (.value of the TensorClass enum).
#
# IMPORTANT: substring semantics, not regex. The keys here are exactly
# the strings that schemas.classify_tensor checks with `if pattern in
# name`. Order matters because the global keys (e.g.
# "model.embed_tokens.weight") could collide with the layer patterns
# (none of them currently do, but we scan globals first to be safe).

_LLAMA_GLOBAL_PATTERNS: Dict[str, str] = {
    # Exact-match patterns from schemas.LLAMA_TENSOR_CLASS_MAP.
    # Substring matching means these match anywhere in the name —
    # for the canonical Llama keys this is unambiguous.
    "model.embed_tokens.weight": "embed_tokens",
    "lm_head.weight": "lm_head",
    "model.norm.weight": "norm",
}

_LLAMA_LAYER_PATTERNS: Dict[str, str] = {
    # Per-layer patterns from schemas.LLAMA_LAYER_PATTERNS.
    "self_attn.q_proj": "attention_q_proj",
    "self_attn.k_proj": "attention_k_proj",
    "self_attn.v_proj": "attention_v_proj",
    "self_attn.o_proj": "attention_o_proj",
    "mlp.gate_proj": "mlp_gate_proj",
    "mlp.up_proj": "mlp_up_proj",
    "mlp.down_proj": "mlp_down_proj",
    "input_layernorm": "norm",
    "post_attention_layernorm": "norm",
}

# Combined map (globals first, then layer patterns). Python dict
# preserves insertion order, and our classify_tensor() scans in that
# order.
_LLAMA_TENSOR_CLASS_MAP: Dict[str, str] = {
    **_LLAMA_GLOBAL_PATTERNS,
    **_LLAMA_LAYER_PATTERNS,
}


LLAMA_3_1_8B_ADAPTER = ModelFamilyAdapter(
    family_id="llama_3_1",
    architecture_id="decoder_only_transformer",
    base_model_id="meta-llama/Llama-3.1-8B",
    instruct_model_id_or_donor_id="meta-llama/Llama-3.1-8B-Instruct",
    tensor_class_map=_LLAMA_TENSOR_CLASS_MAP,
    embedding_tensors=["model.embed_tokens.weight"],
    lm_head_tensors=["lm_head.weight"],
    attention_qkv_tensors=[
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
    ],
    attention_o_tensors=["self_attn.o_proj"],
    mlp_tensors=["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
    norm_tensors=[
        "model.norm.weight",
        "input_layernorm",
        "post_attention_layernorm",
    ],
    rope_or_positioning_type="rope_llama3",
    context_window=131072,
    modality_flags=["text"],
    shape_compatibility_status="verified",
    lineage_confidence=1.0,
    regex_mode=False,  # substring semantics → byte-equivalent to schemas
    citation=(
        "Meta AI 2024. Llama 3.1 8B. "
        "https://huggingface.co/meta-llama/Llama-3.1-8B"
    ),
)


# ---------------------------------------------------------------------------
# OLMo 3 7B adapter
# ---------------------------------------------------------------------------

# OLMo 3 is published with HF-Llama-style tensor naming (split
# self_attn.{q,k,v,o}_proj and Llama-style mlp.{gate,up,down}_proj),
# which is a change from OLMo 2's fused ``att_proj`` /
# ``ff_proj1/ff_proj2/ff_out``. We encode the OLMo-3-on-HF naming
# directly. Status is "untested" until we load a real state-dict.

OLMO_3_7B_ADAPTER = ModelFamilyAdapter(
    family_id="olmo_3",
    architecture_id="decoder_only_transformer",
    # T1-0 OLMO3-LOCAL-DRYRUN-001 confirmed: ``allenai/OLMo-3-7B``
    # returns 401 (does not resolve); ``allenai/Olmo-3-1025-7B`` is
    # the real HF repo path (lowercase 'l' + date suffix). Empirically
    # downloaded + loaded on local RTX 5090.
    base_model_id="allenai/Olmo-3-1025-7B",
    instruct_model_id_or_donor_id="allenai/Olmo-3-7B-Instruct",
    tensor_class_map={
        # Use regex anchors where helpful. ``\\.weight$`` lets us be
        # tolerant of bias suffixes if a particular checkpoint adds
        # them.
        r"^model\.embed_tokens\.weight$": "embed_tokens",
        r"^lm_head\.weight$": "lm_head",
        r"^model\.norm\.weight$": "norm",
        r"self_attn\.q_proj": "attention_q_proj",
        r"self_attn\.k_proj": "attention_k_proj",
        r"self_attn\.v_proj": "attention_v_proj",
        r"self_attn\.o_proj": "attention_o_proj",
        r"mlp\.gate_proj": "mlp_gate_proj",
        r"mlp\.up_proj": "mlp_up_proj",
        r"mlp\.down_proj": "mlp_down_proj",
        r"input_layernorm": "norm",
        r"post_attention_layernorm": "norm",
        # OLMo 3 ships Gemma-style FFN-side normalization on top of
        # the standard pre-norm. T1-0 OLMO3-LOCAL-DRYRUN-001 found
        # 32 of these tensors (one per layer) at 9.01% of the state-
        # dict; classifying them as "norm" closes the gap to 0%.
        r"post_feedforward_layernorm": "norm",
        # OLMo also has ``q_norm`` / ``k_norm`` per attention head in
        # some variants — mark as norm if present.
        r"self_attn\.q_norm": "norm",
        r"self_attn\.k_norm": "norm",
    },
    embedding_tensors=[r"^model\.embed_tokens\.weight$"],
    lm_head_tensors=[r"^lm_head\.weight$"],
    attention_qkv_tensors=[
        r"self_attn\.q_proj",
        r"self_attn\.k_proj",
        r"self_attn\.v_proj",
    ],
    attention_o_tensors=[r"self_attn\.o_proj"],
    mlp_tensors=[
        r"mlp\.gate_proj",
        r"mlp\.up_proj",
        r"mlp\.down_proj",
    ],
    norm_tensors=[
        r"^model\.norm\.weight$",
        r"input_layernorm",
        r"post_attention_layernorm",
        r"post_feedforward_layernorm",
        r"self_attn\.q_norm",
        r"self_attn\.k_norm",
    ],
    rope_or_positioning_type="rope_v1",
    context_window=65536,
    modality_flags=["text"],
    # Graduated from "untested" to "verified" by T1-0 OLMO3-LOCAL-
    # DRYRUN-001 (2026-05-04): full state-dict loaded, all 355
    # tensors classified cleanly post-fix, format-compliance smoke
    # passed.
    shape_compatibility_status="verified",
    lineage_confidence=0.85,
    regex_mode=True,
    citation=(
        "AllenAI 2025. OLMo 3 7B (Olmo-3-1025-7B). "
        "https://huggingface.co/allenai/Olmo-3-1025-7B "
        "(tensor naming verified by T1-0 OLMO3-LOCAL-DRYRUN-001 "
        "state-dict load on local RTX 5090, 2026-05-04)."
    ),
)


# ---------------------------------------------------------------------------
# Gemma 4 E4B adapter
# ---------------------------------------------------------------------------

# Gemma 4 (effective-4B) uses Llama-style split QKV and adds an extra
# pair of layernorms around the FFN block (``pre_feedforward_layernorm``
# and ``post_feedforward_layernorm``) on top of the standard Llama
# ``input_layernorm`` + ``post_attention_layernorm``. The text variant
# is single-modality; the vision-paired variants are out of scope.

GEMMA_4_E4B_ADAPTER = ModelFamilyAdapter(
    family_id="gemma_4",
    architecture_id="decoder_only_transformer",
    base_model_id="google/gemma-4-e4b",
    instruct_model_id_or_donor_id="google/gemma-4-e4b-it",
    tensor_class_map={
        # ------------------------------------------------------------------
        # CRITICAL ORDERING (GEMMA-ADAPTER-PATCH-001 advisor catch):
        # ------------------------------------------------------------------
        # Patterns are matched in dict-iteration (insertion) order; the
        # FIRST match wins. Gemma 4 E4B's `Gemma4AudioAttention`
        # (transformers/models/gemma4/modeling_gemma4.py line 244) and
        # `Gemma4VisionAttention` (line 894) ship with `self_attn.q_proj`
        # / `k_proj` / `v_proj` attributes that produce state-dict keys
        # like `model.audio_tower.layers.0.self_attn.q_proj.linear.weight`.
        # The unanchored substring pattern `self_attn\.q_proj` would match
        # those keys as text-side `attention_q_proj`, double-counting their
        # motion into the text class shares and biasing the SH-5 cross-base
        # table. The anchored multimodal-tower namespace patterns must
        # therefore come BEFORE the substring transformer-block patterns.
        # The `Gemma4ForConditionalGeneration` `lm_head` and the
        # multimodal-namespace `model.language_model.*` text-side
        # embed/norm patterns also come at the top so the
        # `gemma_lm_head_embed` class wins over the Llama-style fallbacks.
        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        # Block 1: Multimodal namespace anchors (HIGHEST PRIORITY)
        # ------------------------------------------------------------------
        # Gemma E4B is `Gemma4ForConditionalGeneration` -> `Gemma4Model`
        # multimodal wrapper -> `language_model: Gemma4TextModel` (line
        # 2164 of source) + `audio_tower` (line 2166) + `vision_tower`
        # (line 2160). `lm_head` is at the top level of the conditional-
        # generation wrapper (line 2484). State-dict keys take the form:
        # - `lm_head.weight`
        # - `model.language_model.embed_tokens.weight`
        # - `model.language_model.norm.weight`
        # - `model.language_model.layers.<N>.<...>` (text-side per-layer)
        # - `model.audio_tower.<...>` (audio modality)
        # - `model.vision_tower.<...>` (vision modality)
        # - `model.audio_projector.<...>` / `model.vision_projector.<...>`
        # - `model.audio_soft_token<...>` / `model.vision_soft_token<...>`
        #
        # The lm_head + multimodal-namespace embed/norm route to a single
        # `gemma_lm_head_embed` class so the verdict's per-class
        # `lm_head_embed_share` row populates as a single coherent unit.
        r"^lm_head\.weight$": "gemma_lm_head_embed",
        r"^model\.language_model\.embed_tokens\.weight$": "gemma_lm_head_embed",
        r"^model\.language_model\.norm\.weight$": "gemma_lm_head_embed",
        # Multimodal towers (audio + vision). MUST precede the unanchored
        # `self_attn\.*` / `mlp\.*` substring patterns below so audio/vision
        # attention + MLP tensors don't double-count into text class shares.
        # CLOUD-FIRE-WAVE-1A-008 (2026-05-06): pre-patch the audio_tower
        # tensors landed in `other` (35.12% unclassified). Post-patch w/o
        # this ordering they would have classified as `attention_q_proj`
        # etc., which is correct for text but biases the SH-5 verdict
        # cross-base table.
        r"^model\.audio_tower\.": "gemma_audio_tower",
        r"^model\.vision_tower\.": "gemma_vision_tower",
        r"^model\.audio_projector\.": "gemma_audio_tower",
        r"^model\.vision_projector\.": "gemma_vision_tower",
        r"^model\.audio_soft_token": "gemma_audio_tower",
        r"^model\.vision_soft_token": "gemma_vision_tower",

        # ------------------------------------------------------------------
        # Block 2: PLE (Per-Layer Embeddings) — must precede Block 3
        # because `embed_tokens_per_layer` would partially substring-match
        # `embed_tokens` in the wrong direction; explicit PLE-first wins.
        # ------------------------------------------------------------------
        # Audit §6 (lane J Gemma E4B Tensor Taxonomy Audit) recommends three
        # coverage patterns. Public-doc names (`per_layer_embedding`,
        # `\.ple\.weight$`, `^model\.altup`) preserved as fallbacks.
        # GEMMA-ADAPTER-PATCH-001: added the actual transformers attribute
        # names from `Gemma4TextModel.__init__` (modeling_gemma4.py lines
        # 1595, 1602, 1608) so the live checkpoint's PLE machinery
        # classifies correctly.
        r"embed_tokens_per_layer": "gemma_ple",
        r"per_layer_embedding": "gemma_ple",
        r"per_layer_model_projection": "gemma_ple",
        r"per_layer_projection_norm": "gemma_ple",
        r"\.ple\.weight$": "gemma_ple",
        r"^model\.altup": "gemma_ple",

        # ------------------------------------------------------------------
        # Block 3: Llama-style fallbacks for embed/lm_head/final norm
        # ------------------------------------------------------------------
        # These patterns are kept so the adapter continues to classify
        # text-only Gemma checkpoints (no `language_model` infix) without
        # breakage. They lose to the Block 1 multimodal-namespace patterns
        # for the multimodal `Gemma4Model` checkpoint, which is correct.
        r"^model\.embed_tokens\.weight$": "embed_tokens",
        r"^model\.norm\.weight$": "norm",

        # ------------------------------------------------------------------
        # Block 4: Per-layer transformer-block patterns (substring-style).
        # ------------------------------------------------------------------
        # These match the text-side language_model decoder layers (because
        # regex.search() is unanchored). They no longer leak into
        # audio_tower / vision_tower namespace because Block 1 wins first.
        r"self_attn\.q_proj": "attention_q_proj",
        r"self_attn\.k_proj": "attention_k_proj",
        r"self_attn\.v_proj": "attention_v_proj",
        r"self_attn\.o_proj": "attention_o_proj",
        r"mlp\.gate_proj": "mlp_gate_proj",
        r"mlp\.up_proj": "mlp_up_proj",
        r"mlp\.down_proj": "mlp_down_proj",
        r"input_layernorm": "norm",
        r"post_attention_layernorm": "norm",
        # Gemma-specific extra layernorms around the FFN block.
        r"pre_feedforward_layernorm": "norm",
        r"post_feedforward_layernorm": "norm",
        # Per-head q/k norms that some Gemma variants ship with.
        r"self_attn\.q_norm": "norm",
        r"self_attn\.k_norm": "norm",

        # ------------------------------------------------------------------
        # Block 5: Embed-magnitude scalar (some Gemma checkpoints ship one)
        # ------------------------------------------------------------------
        r"\.embed_scale$": "embed_tokens",
    },
    embedding_tensors=[r"^model\.embed_tokens\.weight$"],
    lm_head_tensors=[r"^lm_head\.weight$"],
    attention_qkv_tensors=[
        r"self_attn\.q_proj",
        r"self_attn\.k_proj",
        r"self_attn\.v_proj",
    ],
    attention_o_tensors=[r"self_attn\.o_proj"],
    mlp_tensors=[
        r"mlp\.gate_proj",
        r"mlp\.up_proj",
        r"mlp\.down_proj",
    ],
    norm_tensors=[
        r"^model\.norm\.weight$",
        r"input_layernorm",
        r"post_attention_layernorm",
        r"pre_feedforward_layernorm",
        r"post_feedforward_layernorm",
        r"self_attn\.q_norm",
        r"self_attn\.k_norm",
    ],
    rope_or_positioning_type="rope_v1",
    context_window=131072,
    modality_flags=["text"],
    shape_compatibility_status="untested",
    lineage_confidence=0.80,
    regex_mode=True,
    citation=(
        "Google DeepMind 2025. Gemma 4 effective-4B (E4B). "
        "https://huggingface.co/google/gemma-4-e4b "
        "(text-only; vision-paired variants out of scope; "
        "status 'untested' until state_dict-load)."
    ),
)


# ---------------------------------------------------------------------------
# Nemotron Nano 9B v2 adapter
# ---------------------------------------------------------------------------

# Nemotron Nano 9B v2 inherits Llama-3 tensor naming. Per P13 §5.1,
# this means it does NOT count as architecture diversity for T1.
# We encode lineage_confidence=0.30 to make that explicit; T1's
# architecture-diversity guard should refuse to count any adapter
# with lineage_confidence < 0.5 as a non-Llama datapoint.

NEMOTRON_NANO_9B_ADAPTER = ModelFamilyAdapter(
    family_id="nemotron",
    architecture_id="decoder_only_transformer",
    base_model_id="nvidia/Nemotron-Nano-9B-v2",
    instruct_model_id_or_donor_id=None,
    tensor_class_map={
        # Llama-3-style naming verbatim.
        r"^model\.embed_tokens\.weight$": "embed_tokens",
        r"^lm_head\.weight$": "lm_head",
        r"^model\.norm\.weight$": "norm",
        r"self_attn\.q_proj": "attention_q_proj",
        r"self_attn\.k_proj": "attention_k_proj",
        r"self_attn\.v_proj": "attention_v_proj",
        r"self_attn\.o_proj": "attention_o_proj",
        r"mlp\.gate_proj": "mlp_gate_proj",
        r"mlp\.up_proj": "mlp_up_proj",
        r"mlp\.down_proj": "mlp_down_proj",
        r"input_layernorm": "norm",
        r"post_attention_layernorm": "norm",
    },
    embedding_tensors=[r"^model\.embed_tokens\.weight$"],
    lm_head_tensors=[r"^lm_head\.weight$"],
    attention_qkv_tensors=[
        r"self_attn\.q_proj",
        r"self_attn\.k_proj",
        r"self_attn\.v_proj",
    ],
    attention_o_tensors=[r"self_attn\.o_proj"],
    mlp_tensors=[
        r"mlp\.gate_proj",
        r"mlp\.up_proj",
        r"mlp\.down_proj",
    ],
    norm_tensors=[
        r"^model\.norm\.weight$",
        r"input_layernorm",
        r"post_attention_layernorm",
    ],
    rope_or_positioning_type="rope_llama3",
    context_window=131072,
    modality_flags=["text"],
    shape_compatibility_status="untested",
    # Critical: Nemotron Nano is Llama-3-derived. Do NOT let T1
    # treat it as architecture diversity.
    lineage_confidence=0.30,
    regex_mode=True,
    citation=(
        "NVIDIA 2025. Nemotron Nano 9B v2. "
        "https://huggingface.co/nvidia/Nemotron-Nano-9B-v2 "
        "(Llama-3-derived; lineage_confidence=0.30 to guard against "
        "fake architecture diversity per P13 §5.1)."
    ),
)


# ---------------------------------------------------------------------------
# Qwen2.5-7B adapter (P30X)
# ---------------------------------------------------------------------------

# Qwen2.5-7B (`model_type="qwen2"`, `Qwen2ForCausalLM`) uses HF-Llama-style
# split self_attn.{q,k,v,o}_proj + mlp.{gate,up,down}_proj naming, BUT — unlike
# Llama / Mistral / SmolLM3 — the attention q/k/v projections carry an additive
# BIAS tensor (`self_attn.{q,k,v}_proj.bias`). Verified from the REAL
# `model.safetensors.index.json` weight_map (P30X prep 2026-06-01): 339 tensors;
# layer suffixes include `self_attn.q_proj.bias`, `self_attn.k_proj.bias`,
# `self_attn.v_proj.bias` (3 per-layer bias families) alongside the `.weight`
# tensors. `o_proj` has NO bias. The unanchored regex patterns below match BOTH
# the `.weight` and `.bias` keys via re.search (so q/k/v bias tensors classify
# as attention_{q,k,v}_proj, which is the correct class for their motion).
#
# Config facts (Qwen/Qwen2.5-7B config.json, REAL fetch):
#   num_hidden_layers=28, hidden_size=3584, intermediate_size=18944,
#   num_attention_heads=28, num_key_value_heads=4 (GQA 28/4 = 7:1),
#   vocab_size=152064, tie_word_embeddings=False (lm_head.weight present in
#   weight_map => UNTIED), attention_bias unset at top level but q/k/v bias
#   tensors are present on disk (Qwen2 ships qkv bias unconditionally),
#   rope_theta=1e6, max_position_embeddings=131072, rms_norm_eps=1e-6.
#   sliding_window=131072 BUT use_sliding_window=False => SWA NOT active
#   (the field is a vestigial cap equal to the full context window).
#   NO head/logit softcap fields. NoPE: none (all layers use RoPE).

QWEN_2_5_7B_ADAPTER = ModelFamilyAdapter(
    family_id="qwen_2_5",
    architecture_id="decoder_only_transformer",
    base_model_id="Qwen/Qwen2.5-7B",
    instruct_model_id_or_donor_id="Qwen/Qwen2.5-7B-Instruct",
    tensor_class_map={
        r"^model\.embed_tokens\.weight$": "embed_tokens",
        r"^lm_head\.weight$": "lm_head",
        r"^model\.norm\.weight$": "norm",
        # Unanchored: re.search matches both `.weight` AND `.bias` keys.
        # Qwen2.5 q/k/v carry a bias tensor; classifying it as the same
        # attention class as its weight is correct for motion accounting.
        r"self_attn\.q_proj": "attention_q_proj",
        r"self_attn\.k_proj": "attention_k_proj",
        r"self_attn\.v_proj": "attention_v_proj",
        r"self_attn\.o_proj": "attention_o_proj",
        r"mlp\.gate_proj": "mlp_gate_proj",
        r"mlp\.up_proj": "mlp_up_proj",
        r"mlp\.down_proj": "mlp_down_proj",
        r"input_layernorm": "norm",
        r"post_attention_layernorm": "norm",
    },
    embedding_tensors=[r"^model\.embed_tokens\.weight$"],
    lm_head_tensors=[r"^lm_head\.weight$"],
    attention_qkv_tensors=[
        r"self_attn\.q_proj",
        r"self_attn\.k_proj",
        r"self_attn\.v_proj",
    ],
    attention_o_tensors=[r"self_attn\.o_proj"],
    mlp_tensors=[
        r"mlp\.gate_proj",
        r"mlp\.up_proj",
        r"mlp\.down_proj",
    ],
    norm_tensors=[
        r"^model\.norm\.weight$",
        r"input_layernorm",
        r"post_attention_layernorm",
    ],
    rope_or_positioning_type="rope_v1",
    context_window=131072,
    modality_flags=["text"],
    # Graduated to "verified" against the REAL weight_map index (P30X prep):
    # all 12 layer-suffix families + 3 globals classify cleanly; q/k/v bias
    # tensors confirmed present; lm_head present (untied).
    shape_compatibility_status="verified",
    lineage_confidence=0.80,
    regex_mode=True,
    citation=(
        "Qwen Team (Alibaba) 2024. Qwen2.5-7B. "
        "https://huggingface.co/Qwen/Qwen2.5-7B "
        "(model_type=qwen2 / Qwen2ForCausalLM; 28 layers; hidden 3584; "
        "GQA heads 28 query / 4 KV = 7:1; vocab 152064; "
        "tie_word_embeddings=False => lm_head UNTIED and present in weight_map; "
        "qkv_bias=PRESENT: self_attn.{q,k,v}_proj.bias on every layer "
        "(o_proj has no bias); rope_theta=1e6; rms_norm; "
        "sliding_window=131072 BUT use_sliding_window=False so SWA is "
        "INACTIVE (vestigial cap = full context); no NoPE layers; "
        "no head/logit softcap. Tensor naming verified against REAL "
        "model.safetensors.index.json weight_map, P30X prep 2026-06-01)."
    ),
)


# ---------------------------------------------------------------------------
# Mistral-7B-v0.3 adapter (P30X)
# ---------------------------------------------------------------------------

# Mistral-7B-v0.3 (`model_type="mistral"`, `MistralForCausalLM`) uses
# HF-Llama-style split self_attn.{q,k,v,o}_proj + mlp.{gate,up,down}_proj
# naming with NO bias tensors anywhere (verified: 0 `.bias` keys in the REAL
# weight_map; 291 tensors; 9 layer suffixes identical to Llama's per-layer set).
#
# Config facts (mistralai/Mistral-7B-v0.3 config.json, REAL fetch):
#   num_hidden_layers=32, hidden_size=4096, intermediate_size=14336,
#   num_attention_heads=32, num_key_value_heads=8 (GQA 32/8 = 4:1),
#   vocab_size=32768 (v0.3 extended the v0.1/v0.2 vocab from 32000 to 32768),
#   tie_word_embeddings=False (lm_head.weight present in weight_map => UNTIED),
#   rope_theta=1e6, max_position_embeddings=32768, rms_norm_eps=1e-5.
#   CANON SURPRISE: sliding_window=null in v0.3 config => SWA is DISABLED
#   (dense full-context attention). The famous Mistral SWA (4096-token window)
#   was a v0.1 feature; v0.2/v0.3 ship with sliding_window unset. NO NoPE.
#   NO head/logit softcap fields.

MISTRAL_7B_V03_ADAPTER = ModelFamilyAdapter(
    family_id="mistral_7b_v03",
    architecture_id="decoder_only_transformer",
    base_model_id="mistralai/Mistral-7B-v0.3",
    instruct_model_id_or_donor_id="mistralai/Mistral-7B-Instruct-v0.3",
    tensor_class_map={
        r"^model\.embed_tokens\.weight$": "embed_tokens",
        r"^lm_head\.weight$": "lm_head",
        r"^model\.norm\.weight$": "norm",
        r"self_attn\.q_proj": "attention_q_proj",
        r"self_attn\.k_proj": "attention_k_proj",
        r"self_attn\.v_proj": "attention_v_proj",
        r"self_attn\.o_proj": "attention_o_proj",
        r"mlp\.gate_proj": "mlp_gate_proj",
        r"mlp\.up_proj": "mlp_up_proj",
        r"mlp\.down_proj": "mlp_down_proj",
        r"input_layernorm": "norm",
        r"post_attention_layernorm": "norm",
    },
    embedding_tensors=[r"^model\.embed_tokens\.weight$"],
    lm_head_tensors=[r"^lm_head\.weight$"],
    attention_qkv_tensors=[
        r"self_attn\.q_proj",
        r"self_attn\.k_proj",
        r"self_attn\.v_proj",
    ],
    attention_o_tensors=[r"self_attn\.o_proj"],
    mlp_tensors=[
        r"mlp\.gate_proj",
        r"mlp\.up_proj",
        r"mlp\.down_proj",
    ],
    norm_tensors=[
        r"^model\.norm\.weight$",
        r"input_layernorm",
        r"post_attention_layernorm",
    ],
    rope_or_positioning_type="rope_v1",
    context_window=32768,
    modality_flags=["text"],
    # Graduated to "verified" against the REAL weight_map index (P30X prep):
    # all 9 layer-suffix families + 3 globals classify cleanly; 0 bias tensors
    # confirmed; lm_head present (untied).
    shape_compatibility_status="verified",
    lineage_confidence=0.75,
    regex_mode=True,
    citation=(
        "Mistral AI 2024. Mistral-7B-v0.3. "
        "https://huggingface.co/mistralai/Mistral-7B-v0.3 "
        "(model_type=mistral / MistralForCausalLM; 32 layers; hidden 4096; "
        "GQA heads 32 query / 8 KV = 4:1; vocab 32768 (v0.3 vocab extension "
        "from 32000); tie_word_embeddings=False => lm_head UNTIED and present "
        "in weight_map; NO bias tensors anywhere; rope_theta=1e6; rms_norm. "
        "CANON SURPRISE: sliding_window=null in v0.3 => SLIDING-WINDOW "
        "ATTENTION DISABLED (dense full-context); the 4096 SWA window was a "
        "v0.1 feature, dropped in v0.2/v0.3. No NoPE; no softcap. Tensor "
        "naming verified against REAL model.safetensors.index.json weight_map, "
        "P30X prep 2026-06-01)."
    ),
)


# ---------------------------------------------------------------------------
# SmolLM3-3B adapter (P30X)
# ---------------------------------------------------------------------------

# SmolLM3-3B (`model_type="smollm3"`, `SmolLM3ForCausalLM`) uses HF-Llama-style
# split self_attn.{q,k,v,o}_proj + mlp.{gate,up,down}_proj naming with NO bias
# tensors (verified: 0 `.bias` keys; 326 tensors; 9 layer suffixes).
#
# CRITICAL — TIED EMBEDDING: tie_word_embeddings=True AND `lm_head.weight` is
# ABSENT from the REAL weight_map (only 2 globals present: model.embed_tokens
# and model.norm). The output head shares the embedding matrix and is NOT a
# separate on-disk tensor. This adapter therefore declares NO lm_head pattern
# (lm_head_tensors=[]; no lm_head row in tensor_class_map) so that every
# advertised pattern matches a real weight_map key. This is the FIRST tied
# family in the registry (Llama/OLMo/Gemma/Nemotron/Qwen/Mistral are all
# untied). Downstream surgery/merge cells that diff or rescale lm_head must
# route through embed_tokens for this family.
#
# Config facts (HuggingFaceTB/SmolLM3-3B-Base + -3B config.json, REAL fetch):
#   num_hidden_layers=36, hidden_size=2048, intermediate_size=11008,
#   num_attention_heads=16, num_key_value_heads=4 (GQA 16/4 = 4:1),
#   vocab_size=128256 (NOT 49152 — that is SmolLM2's vocab; see CANON SURPRISE),
#   tie_word_embeddings=True (=> lm_head ABSENT/tied), attention_bias=False,
#   rope_theta=5e6, max_position_embeddings=65536, rms_norm_eps=1e-6,
#   use_sliding_window=False, sliding_window=null (no SWA).
#   NoPE: the instruct checkpoint config carries no_rope_layers as a 0/1 mask
#   (1=use RoPE, 0=NoPE/no positional encoding) of length 36 with every 4th
#   layer == 0 (layers 3,7,11,...,35 are NoPE); no_rope_layer_interval=4. The
#   NoPE pattern is an ATTENTION-positional property, NOT a tensor-naming
#   difference — all 36 layers carry the identical q/k/v/o/mlp/norm tensor set,
#   so the tensor_class_map is uniform across NoPE and RoPE layers.
#   NO head/logit softcap. "Dual-mode" = think / no-think system-prompt modes
#   (a chat-template behaviour), unrelated to embedding tying.

SMOLLM3_3B_ADAPTER = ModelFamilyAdapter(
    family_id="smollm3_3b",
    architecture_id="decoder_only_transformer",
    base_model_id="HuggingFaceTB/SmolLM3-3B-Base",
    instruct_model_id_or_donor_id="HuggingFaceTB/SmolLM3-3B",
    tensor_class_map={
        # NOTE: NO lm_head pattern — SmolLM3 ties the output head to
        # embed_tokens and ships NO lm_head.weight on disk.
        r"^model\.embed_tokens\.weight$": "embed_tokens",
        r"^model\.norm\.weight$": "norm",
        r"self_attn\.q_proj": "attention_q_proj",
        r"self_attn\.k_proj": "attention_k_proj",
        r"self_attn\.v_proj": "attention_v_proj",
        r"self_attn\.o_proj": "attention_o_proj",
        r"mlp\.gate_proj": "mlp_gate_proj",
        r"mlp\.up_proj": "mlp_up_proj",
        r"mlp\.down_proj": "mlp_down_proj",
        r"input_layernorm": "norm",
        r"post_attention_layernorm": "norm",
    },
    embedding_tensors=[r"^model\.embed_tokens\.weight$"],
    # Tied: no separate lm_head tensor on disk.
    lm_head_tensors=[],
    attention_qkv_tensors=[
        r"self_attn\.q_proj",
        r"self_attn\.k_proj",
        r"self_attn\.v_proj",
    ],
    attention_o_tensors=[r"self_attn\.o_proj"],
    mlp_tensors=[
        r"mlp\.gate_proj",
        r"mlp\.up_proj",
        r"mlp\.down_proj",
    ],
    norm_tensors=[
        r"^model\.norm\.weight$",
        r"input_layernorm",
        r"post_attention_layernorm",
    ],
    # NoPE every 4th layer; encode in the rope string so the special feature
    # is discoverable without a new dataclass field.
    rope_or_positioning_type="rope_v1_with_nope_every_4",
    context_window=65536,
    modality_flags=["text"],
    # Graduated to "verified" against the REAL weight_map index (P30X prep):
    # all 9 layer-suffix families + 2 globals classify cleanly; 0 bias tensors;
    # lm_head correctly ABSENT (tied) and not declared by the adapter.
    shape_compatibility_status="verified",
    lineage_confidence=0.75,
    regex_mode=True,
    citation=(
        "Hugging Face (HuggingFaceTB) 2025. SmolLM3-3B. "
        "https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base "
        "(model_type=smollm3 / SmolLM3ForCausalLM; 36 layers; hidden 2048; "
        "GQA heads 16 query / 4 KV = 4:1; rope_theta=5e6; rms_norm; "
        "use_sliding_window=False (no SWA). "
        "TIED EMBEDDING: tie_word_embeddings=True => lm_head.weight ABSENT "
        "from weight_map (shares embed_tokens); adapter declares NO lm_head "
        "pattern (first tied family in registry). "
        "NoPE: no_rope_layers 0/1 mask len 36, every 4th layer = 0 "
        "(layers 3,7,...,35 are NoPE), no_rope_layer_interval=4; positional "
        "property only, tensor naming uniform across all layers. "
        "CANON SURPRISE: vocab_size=128256, NOT 49152 (49152 is SmolLM2's "
        "vocab; SmolLM3-3B uses the 128256 Llama-3 tokenizer). 'Dual-mode' = "
        "think/no-think chat-template behaviour, not embedding tying. "
        "Tensor naming verified against REAL model.safetensors.index.json "
        "weight_map, P30X prep 2026-06-01)."
    ),
)


# ---------------------------------------------------------------------------
# Gemma-3-4B adapter (P30X) — MULTIMODAL base, TEXT-ONLY lock
# ---------------------------------------------------------------------------

# Gemma-3-4B (`model_type="gemma3"`, top-level `Gemma3ForConditionalGeneration`)
# is a MULTIMODAL (vision + text) model. P30X is TEXT-ONLY, so this adapter
# classifies ONLY the language-model tensors and records the vision tower +
# multimodal projector tensors as a single EXCLUDED class (the text-only lock).
#
# TEXT-TENSOR PREFIX (load-bearing for downstream merge/surgery cells):
#   The conditional-generation wrapper nests the text decoder under
#   `language_model.model.`. So the REAL text-side keys are:
#     - `language_model.model.embed_tokens.weight`        (global; embed)
#     - `language_model.model.norm.weight`                (global; final norm)
#     - `language_model.model.layers.<N>.<suffix>`        (per-layer text body)
#   There is NO `model.layers.<N>.` plain prefix (0 plain-model.* keys) and
#   NO `lm_head.weight` on disk (TIED — see below). Downstream cells that
#   address Gemma-3 text tensors MUST use the `language_model.model.` prefix.
#   The shared `_LAYER_INDEX_RE` (`model\.layers\.(\d+)\.`) still extracts the
#   layer index correctly because `model.layers.N.` is a substring of
#   `language_model.model.layers.N.<...>`; vision keys
#   (`vision_tower.vision_model.encoder.layers.N.<...>`) do NOT contain that
#   literal substring and so correctly return the layer=-1 sentinel.
#
# EXCLUDED (text-only lock): every `vision_tower.*` key (SigLIP vision encoder)
# and the two `multi_modal_projector.*` keys route to `gemma3_vision_tower`.
# On the REAL gemma-3-4b index this is 439 of 883 tensors (437 vision encoder +
# 2 projector); the 444 text-side tensors are what P30X operates on.
#
# CRITICAL ORDERING (same advisor catch as GEMMA_4_E4B_ADAPTER): the vision
# encoder ALSO ships `self_attn.{q,k,v}_proj` attributes, producing keys like
# `vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight`. The
# unanchored substring patterns `self_attn\.q_proj` (etc.) match those via
# re.search (verified: 54 vision hits each). So the anchored multimodal-tower
# patterns MUST precede the substring transformer-block patterns; first match
# wins under dict-iteration order.
#
# CONFIG FACTS (resolved from the REAL google/gemma-3-4b-pt + -it config.json
# via AutoConfig — both repos byte-identical in structure; P30X prep 2026-06-01):
#   num_hidden_layers=34, hidden_size=2560, intermediate_size=10240,
#   num_attention_heads=8, num_key_value_heads=4 => GQA 2:1 (NOT MHA),
#   head_dim=256 (note 8*256=2048 != hidden 2560; q/o projections are
#   2560<->2048), vocab_size=262208, tie_word_embeddings=True
#   (=> lm_head.weight ABSENT from weight_map; shares embed_tokens),
#   rms_norm_eps=1e-6, max_position_embeddings=131072.
#   query_pre_attn_scalar=256 (== head_dim; attention is scaled by 1/sqrt(256),
#   not by 1/sqrt(hidden/heads)).
#   attn_logit_softcapping=None AND final_logit_softcapping=None — softcapping
#   was REMOVED in Gemma-3 (it was present in Gemma-2). This is the biggest
#   CANON surprise; verified None from the REAL resolved config, not assumed.
#   LOCAL/GLOBAL ALTERNATION: layer_types is a length-34 list with
#   full_attention (global) at layer indices [5,11,17,23,29] (every 6th; period
#   sliding_window_pattern=6, the classic "5 local : 1 global") and
#   sliding_attention (local, window=1024) on the other 29 layers.
#   RoPE differs by layer type: local (sliding) layers use rope_theta=10000
#   (default); global (full) layers use rope_theta=1000000 with a linear
#   factor=8.0. (The on-disk config was authored under transformers
#   4.50.0.dev0; the layer-typed rope/pattern fields are folded into
#   layer_types + per-type rope_scaling in the resolved config.)
#   POST-NORM SANDWICH: like Gemma-2/4, each layer carries input_layernorm +
#   post_attention_layernorm + pre_feedforward_layernorm +
#   post_feedforward_layernorm; attention additionally carries per-head
#   q_norm / k_norm (RMSNorm). NO bias tensors anywhere on the TEXT side
#   (all 218 .bias keys live under vision_tower).
#   The alternation + softcap-removal + GQA + head_dim/scalar facts are an
#   ATTENTION-positional / numeric property, NOT a tensor-naming difference:
#   all 34 layers carry the identical q/k/v/o/q_norm/k_norm/mlp/4-norm tensor
#   set, so the tensor_class_map is uniform across local and global layers.

GEMMA_3_4B_ADAPTER = ModelFamilyAdapter(
    family_id="gemma_3_4b",
    architecture_id="decoder_only_transformer",
    base_model_id="google/gemma-3-4b-pt",
    instruct_model_id_or_donor_id="google/gemma-3-4b-it",
    tensor_class_map={
        # ------------------------------------------------------------------
        # Block 1: Multimodal namespace anchors (HIGHEST PRIORITY).
        # ------------------------------------------------------------------
        # MUST precede the unanchored `self_attn\.*` / `mlp\.*` substring
        # patterns below: the SigLIP vision encoder ships
        # `self_attn.{q,k,v}_proj` attributes whose keys
        # (`vision_tower.vision_model.encoder.layers.N.self_attn.q_proj.*`)
        # would otherwise classify as text-side attention via re.search.
        # The text-only lock records ALL vision + projector tensors as one
        # EXCLUDED `gemma3_vision_tower` class so downstream P30X cells skip
        # them.
        r"^vision_tower\.": "gemma3_vision_tower",
        r"^multi_modal_projector\.": "gemma3_vision_tower",

        # ------------------------------------------------------------------
        # Block 2: Text-side global anchors (embed + final norm).
        # ------------------------------------------------------------------
        # The text decoder is nested under `language_model.model.`. NOTE: NO
        # lm_head pattern — Gemma-3 ties the output head to embed_tokens
        # (tie_word_embeddings=True) and ships NO lm_head.weight on disk.
        r"^language_model\.model\.embed_tokens\.weight$": "embed_tokens",
        r"^language_model\.model\.norm\.weight$": "norm",

        # ------------------------------------------------------------------
        # Block 3: Per-layer transformer-block patterns (substring-style).
        # ------------------------------------------------------------------
        # These match the text-side language_model decoder layers
        # (`language_model.model.layers.<N>.<suffix>`) via unanchored
        # re.search. They no longer leak into the vision_tower namespace
        # because Block 1 wins first. No `.bias` keys exist on the text side,
        # so these match only the `.weight` tensors.
        r"self_attn\.q_proj": "attention_q_proj",
        r"self_attn\.k_proj": "attention_k_proj",
        r"self_attn\.v_proj": "attention_v_proj",
        r"self_attn\.o_proj": "attention_o_proj",
        r"mlp\.gate_proj": "mlp_gate_proj",
        r"mlp\.up_proj": "mlp_up_proj",
        r"mlp\.down_proj": "mlp_down_proj",
        r"input_layernorm": "norm",
        r"post_attention_layernorm": "norm",
        # Gemma post-norm sandwich: extra layernorms around the FFN block.
        r"pre_feedforward_layernorm": "norm",
        r"post_feedforward_layernorm": "norm",
        # Per-head q/k RMSNorms (present on every Gemma-3 attention block).
        r"self_attn\.q_norm": "norm",
        r"self_attn\.k_norm": "norm",
    },
    embedding_tensors=[r"^language_model\.model\.embed_tokens\.weight$"],
    # Tied: no separate lm_head tensor on disk (tie_word_embeddings=True).
    lm_head_tensors=[],
    attention_qkv_tensors=[
        r"self_attn\.q_proj",
        r"self_attn\.k_proj",
        r"self_attn\.v_proj",
    ],
    attention_o_tensors=[r"self_attn\.o_proj"],
    mlp_tensors=[
        r"mlp\.gate_proj",
        r"mlp\.up_proj",
        r"mlp\.down_proj",
    ],
    norm_tensors=[
        r"^language_model\.model\.norm\.weight$",
        r"input_layernorm",
        r"post_attention_layernorm",
        r"pre_feedforward_layernorm",
        r"post_feedforward_layernorm",
        r"self_attn\.q_norm",
        r"self_attn\.k_norm",
    ],
    # RoPE differs by layer type (local theta=1e4 / global theta=1e6 + linear
    # factor 8). Encode the alternation in the rope string so the special
    # feature is discoverable without a new dataclass field.
    rope_or_positioning_type="rope_v1_local_global_alternating_5to1",
    context_window=131072,
    # MULTIMODAL model, but P30X locks to TEXT ONLY. modality_flags reflects
    # the text-only operating scope; the vision tensors are recorded EXCLUDED
    # via the gemma3_vision_tower class (NOT classified as text).
    modality_flags=["text"],
    # Graduated to "verified" against the REAL weight_map index (P30X prep,
    # consistent with the Qwen/Mistral/SmolLM3 cohort): all text-side
    # layer-suffix families + 2 text globals classify cleanly; lm_head
    # correctly ABSENT (tied) and not declared; every vision_tower /
    # multi_modal_projector tensor lands in the EXCLUDED gemma3_vision_tower
    # class (text-only lock holds; 0 vision keys leak into a text class).
    shape_compatibility_status="verified",
    lineage_confidence=0.80,
    regex_mode=True,
    citation=(
        "Google DeepMind 2025. Gemma-3-4B. "
        "https://huggingface.co/google/gemma-3-4b-pt "
        "(model_type=gemma3 / Gemma3ForConditionalGeneration MULTIMODAL "
        "vision+text wrapper; text decoder nested under `language_model.model.`; "
        "34 layers; hidden 2560; intermediate 10240; "
        "GQA heads 8 query / 4 KV = 2:1 (NOT MHA); head_dim 256; "
        "vocab 262208; tie_word_embeddings=True => lm_head.weight ABSENT from "
        "weight_map (shares embed_tokens), adapter declares NO lm_head pattern; "
        "rms_norm_eps=1e-6; query_pre_attn_scalar=256 (=head_dim). "
        "CANON SURPRISES (all from REAL resolved config): (1) GQA, not MHA; "
        "(2) attn_logit_softcapping=None AND final_logit_softcapping=None — "
        "logit SOFTCAPPING WAS REMOVED in Gemma-3 (present in Gemma-2); "
        "(3) vocab 262208, not a round 256k. "
        "Local/global attention: layer_types len-34, full_attention (global, "
        "rope_theta=1e6, linear factor 8) at layers [5,11,17,23,29] (every 6th; "
        "period 6 = 5 local : 1 global); sliding_attention (local, "
        "window=1024, rope_theta=1e4) on the other 29 layers; positional/numeric "
        "property only, tensor naming uniform across all layers. "
        "Post-norm sandwich: input + post_attention + pre_feedforward + "
        "post_feedforward layernorms + per-head q_norm/k_norm; NO bias on the "
        "text side (all 218 .bias keys are vision_tower). "
        "TEXT-ONLY LOCK: vision_tower.* (437) + multi_modal_projector.* (2) "
        "tensors recorded EXCLUDED as gemma3_vision_tower (439 of 883); the 444 "
        "text tensors are what P30X operates on. Tensor naming verified against "
        "REAL model.safetensors.index.json weight_map (pt + it identical), "
        "P30X prep 2026-06-01)."
    ),
)


# ---------------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------------

_ADAPTERS: Dict[str, ModelFamilyAdapter] = {
    LLAMA_3_1_8B_ADAPTER.family_id: LLAMA_3_1_8B_ADAPTER,
    OLMO_3_7B_ADAPTER.family_id: OLMO_3_7B_ADAPTER,
    GEMMA_4_E4B_ADAPTER.family_id: GEMMA_4_E4B_ADAPTER,
    NEMOTRON_NANO_9B_ADAPTER.family_id: NEMOTRON_NANO_9B_ADAPTER,
    QWEN_2_5_7B_ADAPTER.family_id: QWEN_2_5_7B_ADAPTER,
    MISTRAL_7B_V03_ADAPTER.family_id: MISTRAL_7B_V03_ADAPTER,
    SMOLLM3_3B_ADAPTER.family_id: SMOLLM3_3B_ADAPTER,
    GEMMA_3_4B_ADAPTER.family_id: GEMMA_3_4B_ADAPTER,
}


def get_adapter(family_id: str) -> ModelFamilyAdapter:
    """Look up an adapter by family-id.

    Raises
    ------
    KeyError
        If ``family_id`` is not registered.
    """
    if family_id not in _ADAPTERS:
        raise KeyError(
            f"Unknown family_id {family_id!r}; "
            f"valid: {sorted(_ADAPTERS)}"
        )
    return _ADAPTERS[family_id]


def list_adapters() -> List[ModelFamilyAdapter]:
    """Return all registered adapters."""
    return list(_ADAPTERS.values())


# ---------------------------------------------------------------------------
# Pattern matching helpers
# ---------------------------------------------------------------------------


def _pattern_matches(pattern: str, name: str, regex_mode: bool) -> bool:
    """Whether ``pattern`` matches ``name`` under the adapter's mode."""
    if regex_mode:
        try:
            return re.search(pattern, name) is not None
        except re.error:
            # Defensive: treat malformed regex as "no match" rather
            # than raising. Adapter authors should fix the pattern.
            return False
    return pattern in name


def classify_tensor(name: str, adapter: ModelFamilyAdapter) -> str:
    """Return the tensor class for ``name`` under ``adapter``.

    Returns ``"other"`` if no pattern matches, mirroring
    ``schemas.classify_tensor``'s ``TensorClass.OTHER`` fallback.
    """
    for pattern, cls in adapter.tensor_class_map.items():
        if _pattern_matches(pattern, name, adapter.regex_mode):
            return cls
    return "other"


# Pre-compiled regex for layer-index extraction. The HF transformers
# convention is ``model.layers.<N>.…`` for every per-layer tensor
# across the families this module knows about (Llama, OLMo 3, Gemma 4,
# Nemotron). Compiling once at module import keeps the helper cheap
# enough to call on every tensor in a 8B-parameter state-dict.
_LAYER_INDEX_RE = re.compile(r"model\.layers\.(\d+)\.")


def classify_tensor_with_layer(
    name: str,
    adapter: ModelFamilyAdapter,
) -> Tuple[str, int]:
    """Return ``(tensor_class, layer_index)`` for ``name`` under ``adapter``.

    The class component agrees byte-for-byte with
    :func:`classify_tensor` — this helper is the layer-index-aware
    sibling of that function, intended as the integration point for
    ``sensitivity.py`` / ``pd_signals.py`` / ``merge_methods.py`` /
    ``donor_advantage.py`` whose existing call sites consume a
    ``(class, layer_index)`` tuple from
    ``schemas.classify_tensor``.

    The layer index is extracted from the standard HF transformers
    naming pattern ``model.layers.<N>.…`` — the convention used by
    every family this module supports (Llama 3.1, OLMo 3, Gemma 4,
    Nemotron).

    Sentinel value
    --------------
    For tensors that do not live inside a per-layer block — embedding
    (``model.embed_tokens.weight``), unembedding head
    (``lm_head.weight``), final norm (``model.norm.weight``), or any
    tensor whose name doesn't match ``model.layers.<N>.``\\ — the
    returned ``layer_index`` is ``-1``. Callers that bin tensors by
    layer should treat ``-1`` as the "global / non-layer" bucket.

    Parameters
    ----------
    name
        Tensor name, e.g. ``"model.layers.7.self_attn.q_proj.weight"``.
    adapter
        Family adapter used for classification.

    Returns
    -------
    tuple of (str, int)
        ``(tensor_class, layer_index)``. ``tensor_class`` is one of
        the class strings the adapter defines (``"embed_tokens"``,
        ``"lm_head"``, ``"norm"``, ``"attention_q_proj"``, ...) or
        ``"other"`` for unmatched names. ``layer_index`` is ``-1``
        for non-layer tensors, otherwise the integer N from
        ``model.layers.N.``.

    Examples
    --------
    >>> classify_tensor_with_layer(
    ...     "model.layers.7.self_attn.q_proj.weight",
    ...     LLAMA_3_1_8B_ADAPTER,
    ... )
    ('attention_q_proj', 7)
    >>> classify_tensor_with_layer(
    ...     "lm_head.weight",
    ...     LLAMA_3_1_8B_ADAPTER,
    ... )
    ('lm_head', -1)
    """
    cls = classify_tensor(name, adapter)
    m = _LAYER_INDEX_RE.search(name)
    if m is None:
        return cls, -1
    try:
        return cls, int(m.group(1))
    except ValueError:
        # Defensive: regex matched ``\d+`` so int() should never fail,
        # but guard anyway for forward-compat with non-decimal index
        # schemes.
        return cls, -1


# ---------------------------------------------------------------------------
# Family detection
# ---------------------------------------------------------------------------

# Distinctive markers used by detect_family() to fingerprint a state
# dict's tensor names. The score for each adapter is the number of
# distinctive markers found in the keys; ties go to the adapter with
# higher lineage_confidence (Llama-3.1 wins ties because it is the
# default fallback per the spec).

_DISTINCTIVE_MARKERS: Dict[str, List[str]] = {
    # Llama-3.1: standard HF naming. Every Llama-derived family will
    # ALSO match these — that's by design; we use lineage_confidence
    # to break ties downstream.
    "llama_3_1": [
        "model.embed_tokens.weight",
        "self_attn.q_proj",
        "mlp.gate_proj",
    ],
    # OLMo 3: per-head q_norm / k_norm are distinctive among the
    # families we support. (Gemma also has them in some variants;
    # tie-breaker handled below.)
    "olmo_3": [
        "self_attn.q_norm",
        "self_attn.k_norm",
    ],
    # Gemma 4: pre/post feedforward layernorms are uniquely Gemma.
    "gemma_4": [
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ],
    # Nemotron: no unique tensor markers — it's Llama-3-naming-
    # verbatim. Detection relies on a config-side hint that we
    # don't have access to from state-dict keys alone, so Nemotron
    # is intentionally never the auto-detected family from a key
    # list; callers who know they have Nemotron must call
    # ``get_adapter("nemotron")`` directly.
    "nemotron": [],
}


def detect_family(
    state_dict_keys: Iterable[str],
) -> ModelFamilyAdapter:
    """Auto-detect the family from a state-dict's tensor names.

    Falls back to ``LLAMA_3_1_8B_ADAPTER`` when the fingerprint is
    ambiguous, but with the adapter's ``lineage_confidence`` reported
    via the returned object's existing field (the registry copy of
    the Llama adapter is unchanged; if the caller wants to know
    "we fell back", they should compare the markers themselves).

    Per the spec: "Default ``detect_family()`` falls back to
    ``LLAMA_3_1_8B_ADAPTER`` when fingerprint is ambiguous (with
    ``lineage_confidence < 0.5``)." Since we want to keep the
    registry adapter immutable (frozen dataclass), the documented
    behavior is: if NO distinctive markers are found, we return a
    *copy* of the Llama adapter with ``lineage_confidence=0.30`` so
    downstream gates can refuse to graduate the run.

    Parameters
    ----------
    state_dict_keys
        Iterable of tensor names from a model's state-dict
        (typically ``state_dict.keys()``).

    Returns
    -------
    ModelFamilyAdapter
        The best-matching adapter. If the match is unambiguous, a
        shared instance from the registry. If the match is ambiguous
        (no distinctive markers found), a fresh
        ``LLAMA_3_1_8B_ADAPTER`` copy with ``lineage_confidence=0.30``
        signalling the fallback.
    """
    keys = list(state_dict_keys)
    keys_blob = "\n".join(keys)

    scores: Dict[str, int] = {}
    for family_id, markers in _DISTINCTIVE_MARKERS.items():
        if not markers:
            scores[family_id] = 0
            continue
        scores[family_id] = sum(1 for m in markers if m in keys_blob)

    # Family-specific tie-breakers:
    # - If gemma_4 has any markers, prefer it over olmo_3 (its
    #   markers are more specific).
    # - Llama-3.1 markers are matched by every Llama-derived family;
    #   we only return llama_3_1 if no other family has stronger
    #   markers.
    best_specific = None
    best_specific_score = 0
    for family_id in ("gemma_4", "olmo_3"):
        if scores.get(family_id, 0) > best_specific_score:
            best_specific = family_id
            best_specific_score = scores[family_id]

    if best_specific is not None and best_specific_score > 0:
        return _ADAPTERS[best_specific]

    # No specific family matched. If basic Llama markers are present,
    # return the canonical Llama adapter unchanged.
    if scores.get("llama_3_1", 0) >= 2:
        return LLAMA_3_1_8B_ADAPTER

    # Truly ambiguous: return Llama fallback with lowered confidence.
    # We construct a fresh dataclass instance because the registry
    # adapter is frozen.
    return ModelFamilyAdapter(
        family_id=LLAMA_3_1_8B_ADAPTER.family_id,
        architecture_id=LLAMA_3_1_8B_ADAPTER.architecture_id,
        base_model_id=LLAMA_3_1_8B_ADAPTER.base_model_id,
        instruct_model_id_or_donor_id=(
            LLAMA_3_1_8B_ADAPTER.instruct_model_id_or_donor_id
        ),
        tensor_class_map=LLAMA_3_1_8B_ADAPTER.tensor_class_map,
        embedding_tensors=LLAMA_3_1_8B_ADAPTER.embedding_tensors,
        lm_head_tensors=LLAMA_3_1_8B_ADAPTER.lm_head_tensors,
        attention_qkv_tensors=LLAMA_3_1_8B_ADAPTER.attention_qkv_tensors,
        attention_o_tensors=LLAMA_3_1_8B_ADAPTER.attention_o_tensors,
        mlp_tensors=LLAMA_3_1_8B_ADAPTER.mlp_tensors,
        norm_tensors=LLAMA_3_1_8B_ADAPTER.norm_tensors,
        rope_or_positioning_type=LLAMA_3_1_8B_ADAPTER.rope_or_positioning_type,
        context_window=LLAMA_3_1_8B_ADAPTER.context_window,
        modality_flags=LLAMA_3_1_8B_ADAPTER.modality_flags,
        shape_compatibility_status="untested",
        lineage_confidence=0.30,  # < 0.5 ⇒ ambiguous fallback per spec
        regex_mode=LLAMA_3_1_8B_ADAPTER.regex_mode,
        citation=(
            f"Auto-detected fallback to llama_3_1; "
            f"distinctive-marker scores: {scores!r}"
        ),
    )


# ---------------------------------------------------------------------------
# Shape compatibility report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShapeCompatibilityReport:
    """Result of comparing two state-dicts under a family adapter.

    Attributes
    ----------
    base_family_id
        family_id of the adapter used to interpret tensor names.
    n_tensors_base / n_tensors_donor
        Total tensor counts.
    n_shape_match
        Number of tensors present in both with identical shapes.
    n_shape_mismatch
        Number of tensors present in both but with differing shapes.
        These are typically embedding / lm_head when vocab differs.
    n_only_base / n_only_donor
        Tensors present in only one side.
    mismatched_tensors
        List of ``(name, base_shape, donor_shape)`` for the
        mismatched cases.
    classified_overage_pct
        Percentage of tensors whose name resolves to ``"other"``
        under the adapter (a high value indicates the adapter
        doesn't know about this family — likely a misconfiguration).
    is_compatible
        Heuristic: ``True`` if 0 shape mismatches and ≤1% classified
        overage.
    """

    base_family_id: str
    n_tensors_base: int
    n_tensors_donor: int
    n_shape_match: int
    n_shape_mismatch: int
    n_only_base: int
    n_only_donor: int
    mismatched_tensors: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = (
        field(default_factory=list)
    )
    classified_overage_pct: float = 0.0
    is_compatible: bool = False


def verify_shape_compatibility(
    base_state_dict,
    donor_state_dict,
    adapter: ModelFamilyAdapter,
) -> ShapeCompatibilityReport:
    """Verify base/donor state-dicts share the adapter's expected shape pattern.

    Parameters
    ----------
    base_state_dict
        Mapping from tensor name to a tensor (or anything with a
        ``.shape`` attribute or a ``shape`` key).
    donor_state_dict
        Same as ``base_state_dict`` for the donor.
    adapter
        Family adapter used for classification.

    Returns
    -------
    ShapeCompatibilityReport
    """

    def _shape_of(t) -> Tuple[int, ...]:
        if hasattr(t, "shape"):
            try:
                return tuple(int(d) for d in t.shape)
            except TypeError:
                return tuple(t.shape)
        if isinstance(t, dict) and "shape" in t:
            return tuple(int(d) for d in t["shape"])
        if isinstance(t, (list, tuple)):
            return tuple(int(d) for d in t)
        return ()

    base_keys = set(base_state_dict.keys())
    donor_keys = set(donor_state_dict.keys())

    only_base = base_keys - donor_keys
    only_donor = donor_keys - base_keys
    shared = base_keys & donor_keys

    n_match = 0
    n_mismatch = 0
    mismatched: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []
    for name in shared:
        bs = _shape_of(base_state_dict[name])
        ds = _shape_of(donor_state_dict[name])
        if bs == ds:
            n_match += 1
        else:
            n_mismatch += 1
            mismatched.append((name, bs, ds))

    n_other = sum(
        1 for n in base_keys if classify_tensor(n, adapter) == "other"
    )
    overage_pct = (
        100.0 * n_other / max(1, len(base_keys))
    )

    is_compatible = (
        n_mismatch == 0
        and overage_pct <= 1.0
    )

    return ShapeCompatibilityReport(
        base_family_id=adapter.family_id,
        n_tensors_base=len(base_keys),
        n_tensors_donor=len(donor_keys),
        n_shape_match=n_match,
        n_shape_mismatch=n_mismatch,
        n_only_base=len(only_base),
        n_only_donor=len(only_donor),
        mismatched_tensors=sorted(mismatched),
        classified_overage_pct=overage_pct,
        is_compatible=is_compatible,
    )


# ---------------------------------------------------------------------------
# Compatibility card
# ---------------------------------------------------------------------------


def compatibility_card(
    adapter: ModelFamilyAdapter,
    state_dict_keys: Optional[Iterable[str]] = None,
) -> Dict[str, object]:
    """Emit a compatibility card describing the family + (optional) keys.

    The card is a plain dict of JSON-serializable values for embedding
    in run reports, the modification-manifest registry, or
    Cartography donor cards.

    Parameters
    ----------
    adapter
        Family adapter to describe.
    state_dict_keys
        Optional state-dict key list. When provided, the card adds a
        per-class breakdown (how many tensors land in each class) and
        an "unclassified" count (``"other"``).

    Returns
    -------
    dict
        Plain-dict card.
    """
    card: Dict[str, object] = {
        "family_id": adapter.family_id,
        "architecture_id": adapter.architecture_id,
        "base_model_id": adapter.base_model_id,
        "instruct_or_donor_id": adapter.instruct_model_id_or_donor_id,
        "rope_or_positioning_type": adapter.rope_or_positioning_type,
        "context_window": adapter.context_window,
        "modality_flags": list(adapter.modality_flags),
        "shape_compatibility_status": adapter.shape_compatibility_status,
        "lineage_confidence": adapter.lineage_confidence,
        "regex_mode": adapter.regex_mode,
        "n_class_patterns": len(adapter.tensor_class_map),
        "citation": adapter.citation,
    }

    if state_dict_keys is not None:
        keys = list(state_dict_keys)
        per_class: Dict[str, int] = {}
        for name in keys:
            cls = classify_tensor(name, adapter)
            per_class[cls] = per_class.get(cls, 0) + 1
        n_other = per_class.get("other", 0)
        card["n_keys"] = len(keys)
        card["per_class_counts"] = dict(sorted(per_class.items()))
        card["n_unclassified"] = n_other
        card["unclassified_pct"] = (
            100.0 * n_other / max(1, len(keys))
        )

    return card


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "ModelFamilyAdapter",
    "ShapeCompatibilityReport",
    "LLAMA_3_1_8B_ADAPTER",
    "OLMO_3_7B_ADAPTER",
    "GEMMA_4_E4B_ADAPTER",
    "NEMOTRON_NANO_9B_ADAPTER",
    "QWEN_2_5_7B_ADAPTER",
    "MISTRAL_7B_V03_ADAPTER",
    "SMOLLM3_3B_ADAPTER",
    "GEMMA_3_4B_ADAPTER",
    "detect_family",
    "get_adapter",
    "list_adapters",
    "classify_tensor",
    "classify_tensor_with_layer",
    "verify_shape_compatibility",
    "compatibility_card",
]
