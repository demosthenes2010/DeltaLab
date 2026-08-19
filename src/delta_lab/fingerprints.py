"""Delta fingerprinting — per-tensor, per-layer, and global analysis.

Consumes streaming tensor metrics from tensor_stream.py and produces
DonorFingerprint objects with ranked tensor lists, layer heatmaps,
Gini concentration, and donor cards.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from .schemas import (
    DonorFingerprint,
    LayerMetric,
    TensorClass,
    TensorMetric,
)


# ---------------------------------------------------------------------------
# Gini concentration
# ---------------------------------------------------------------------------

def gini(values: Sequence[float]) -> float:
    """Gini coefficient of a non-negative vector.

    Gini = sum_i sum_j |x_i - x_j| / (2 * n * sum(x) + eps)
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[arr >= 0]
    n = len(arr)
    if n < 2 or arr.sum() < 1e-30:
        return 0.0
    arr_sorted = np.sort(arr)
    index = np.arange(1, n + 1)
    return float((2.0 * (index * arr_sorted).sum() / (n * arr_sorted.sum())) - (n + 1) / n)


# ---------------------------------------------------------------------------
# Build fingerprint from tensor metrics
# ---------------------------------------------------------------------------

def build_fingerprint(
    donor_id: str,
    base_id: str,
    tensor_metrics: List[TensorMetric],
    domain: str = "",
    license_str: str = "unknown",
    near_zero_threshold: float = 1e-7,
) -> DonorFingerprint:
    """Assemble a DonorFingerprint from per-tensor metrics."""
    global_norm_sq = 0.0
    base_global_sq = 0.0
    delta_norms: List[float] = []
    relative_drifts: List[float] = []

    layers: Dict[int, Dict[str, float]] = defaultdict(lambda: {
        "total_sq": 0.0, "attn_sq": 0.0, "mlp_sq": 0.0, "norm_sq": 0.0,
    })
    class_sq: Dict[str, float] = defaultdict(float)

    for tm in tensor_metrics:
        n2 = tm.delta_norm ** 2
        global_norm_sq += n2
        base_global_sq += tm.base_norm ** 2
        delta_norms.append(tm.delta_norm)
        relative_drifts.append(tm.delta_relative_norm)

        tc = tm.tensor_class
        class_sq[tc.value] += n2

        li = tm.layer_index
        if li >= 0:
            layers[li]["total_sq"] += n2
            if tc in (TensorClass.ATTENTION_Q, TensorClass.ATTENTION_K,
                      TensorClass.ATTENTION_V, TensorClass.ATTENTION_O):
                layers[li]["attn_sq"] += n2
            elif tc in (TensorClass.MLP_GATE, TensorClass.MLP_UP, TensorClass.MLP_DOWN):
                layers[li]["mlp_sq"] += n2
            elif tc == TensorClass.NORM:
                layers[li]["norm_sq"] += n2

    global_norm = math.sqrt(global_norm_sq)
    base_global = math.sqrt(base_global_sq)
    eps = 1e-10

    n_changed = sum(1 for n in delta_norms if n > near_zero_threshold)
    n_near_zero = len(delta_norms) - n_changed

    layer_metrics: List[LayerMetric] = []
    for li in sorted(layers.keys()):
        ld = layers[li]
        ln = math.sqrt(ld["total_sq"])
        layer_metrics.append(LayerMetric(
            layer_index=li,
            layer_delta_norm=ln,
            layer_relative_delta_norm=ln / (base_global + eps),
            layer_delta_share=ld["total_sq"] / (global_norm_sq + eps),
            attention_share=ld["attn_sq"] / (ld["total_sq"] + eps),
            mlp_share=ld["mlp_sq"] / (ld["total_sq"] + eps),
            norm_share=ld["norm_sq"] / (ld["total_sq"] + eps),
        ))

    embed_sq = class_sq.get(TensorClass.EMBED_TOKENS.value, 0.0)
    lm_head_sq = class_sq.get(TensorClass.LM_HEAD.value, 0.0)
    attn_sq = sum(class_sq.get(t.value, 0.0) for t in [
        TensorClass.ATTENTION_Q, TensorClass.ATTENTION_K,
        TensorClass.ATTENTION_V, TensorClass.ATTENTION_O,
    ])
    mlp_sq_total = sum(class_sq.get(t.value, 0.0) for t in [
        TensorClass.MLP_GATE, TensorClass.MLP_UP, TensorClass.MLP_DOWN,
    ])
    norm_sq_total = class_sq.get(TensorClass.NORM.value, 0.0)

    rd_arr = np.asarray(relative_drifts)

    return DonorFingerprint(
        donor_id=donor_id,
        base_id=base_id,
        global_delta_norm=global_norm,
        global_relative_delta_norm=global_norm / (base_global + eps),
        num_tensors_changed=n_changed,
        num_tensors_near_zero=n_near_zero,
        mean_tensor_relative_drift=float(rd_arr.mean()) if len(rd_arr) > 0 else 0.0,
        median_tensor_relative_drift=float(np.median(rd_arr)) if len(rd_arr) > 0 else 0.0,
        max_tensor_relative_drift=float(rd_arr.max()) if len(rd_arr) > 0 else 0.0,
        delta_gini=gini(delta_norms),
        embedding_share=embed_sq / (global_norm_sq + eps),
        lm_head_share=lm_head_sq / (global_norm_sq + eps),
        attention_share=attn_sq / (global_norm_sq + eps),
        mlp_share=mlp_sq_total / (global_norm_sq + eps),
        norm_share=norm_sq_total / (global_norm_sq + eps),
        tensor_metrics=tensor_metrics,
        layer_metrics=layer_metrics,
        domain=domain,
        license=license_str,
    )


# ---------------------------------------------------------------------------
# Donor card (markdown)
# ---------------------------------------------------------------------------

def render_donor_card(fp: DonorFingerprint, n_top: int = 20) -> str:
    """Render a markdown donor card from a fingerprint."""
    lines: List[str] = [
        f"# Donor Card: {fp.donor_id}",
        "",
        "## Verdict",
        f"- Admission: {fp.admission.value}",
        f"- Compatibility: {fp.compatibility.value}",
        "",
        "## Lineage",
        f"- Base: {fp.base_id}",
        f"- Domain: {fp.domain}",
        f"- License: {fp.license}",
        "",
        "## Delta Fingerprint",
        f"- Global delta norm: {fp.global_delta_norm:.6f}",
        f"- Relative delta norm: {fp.global_relative_delta_norm:.6f}",
        f"- Delta Gini: {fp.delta_gini:.4f}",
        f"- Tensors changed: {fp.num_tensors_changed}",
        f"- Tensors near-zero: {fp.num_tensors_near_zero}",
        "",
        "## Movement Distribution",
        f"- Embedding share: {fp.embedding_share:.4f}",
        f"- LM head share: {fp.lm_head_share:.4f}",
        f"- Attention share: {fp.attention_share:.4f}",
        f"- MLP share: {fp.mlp_share:.4f}",
        f"- Norm share: {fp.norm_share:.4f}",
        "",
    ]

    by_abs = sorted(fp.tensor_metrics, key=lambda t: t.delta_norm, reverse=True)[:n_top]
    lines.append(f"## Top {n_top} Tensors by Absolute Delta")
    lines.append("")
    lines.append("| Tensor | Class | Delta Norm | Relative | Share |")
    lines.append("|---|---|---:|---:|---:|")
    total = fp.global_delta_norm ** 2
    for tm in by_abs:
        share = (tm.delta_norm ** 2) / (total + 1e-10)
        lines.append(
            f"| {tm.tensor_name} | {tm.tensor_class.value} "
            f"| {tm.delta_norm:.6f} | {tm.delta_relative_norm:.6f} "
            f"| {share:.4f} |"
        )

    by_rel = sorted(fp.tensor_metrics, key=lambda t: t.delta_relative_norm, reverse=True)[:n_top]
    lines.append("")
    lines.append(f"## Top {n_top} Tensors by Relative Delta")
    lines.append("")
    lines.append("| Tensor | Class | Relative | Absolute |")
    lines.append("|---|---|---:|---:|")
    for tm in by_rel:
        lines.append(
            f"| {tm.tensor_name} | {tm.tensor_class.value} "
            f"| {tm.delta_relative_norm:.6f} | {tm.delta_norm:.6f} |"
        )

    if fp.layer_metrics:
        lines.append("")
        lines.append("## Layer Heatmap")
        lines.append("")
        lines.append("| Layer | Delta Norm | Share | Attn% | MLP% | Norm% |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for lm in fp.layer_metrics:
            lines.append(
                f"| {lm.layer_index} | {lm.layer_delta_norm:.6f} "
                f"| {lm.layer_delta_share:.4f} "
                f"| {lm.attention_share:.2f} | {lm.mlp_share:.2f} "
                f"| {lm.norm_share:.4f} |"
            )

    risk_flags: List[str] = []
    if fp.global_relative_delta_norm > 0.05:
        risk_flags.append(f"HIGH global relative drift: {fp.global_relative_delta_norm:.4f}")
    if fp.embedding_share > 0.10:
        risk_flags.append(f"HIGH embedding movement share: {fp.embedding_share:.4f}")
    if fp.lm_head_share > 0.10:
        risk_flags.append(f"HIGH lm_head movement share: {fp.lm_head_share:.4f}")

    if risk_flags:
        lines.append("")
        lines.append("## Risk Flags")
        for f in risk_flags:
            lines.append(f"- {f}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Layer heatmap CSV
# ---------------------------------------------------------------------------

def layer_heatmap_csv(layer_metrics: List[LayerMetric]) -> str:
    """Render layer metrics as CSV."""
    lines = ["layer_index,delta_norm,relative_norm,share,attn_pct,mlp_pct,norm_pct"]
    for lm in layer_metrics:
        lines.append(
            f"{lm.layer_index},{lm.layer_delta_norm:.6f},"
            f"{lm.layer_relative_delta_norm:.6f},{lm.layer_delta_share:.6f},"
            f"{lm.attention_share:.4f},{lm.mlp_share:.4f},{lm.norm_share:.4f}"
        )
    return "\n".join(lines)
