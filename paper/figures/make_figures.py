"""Delta Lab paper figures — every number receipt- or canon-verified.

Fig 1a: P30-131 feature_top1_flip_conditional_audit.csv, scope=within_DS
        (raw_auc vs residual_auc per feature; damage-vs-rest label).
Fig 1b: canon 03 L142-144 in-sample vs held-out directional AUC.
Fig 2:  P25_CROSS_RAIL_RECEIPTS.jsonl option-A pick rates, 4 rails (the pack talks).
Fig 3:  canon 03 L160-162 + Stable rows: retention vs lambda.
This script IS the figure receipt: numbers appear here as literals with sources.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_RAW, C_RES = "#0072B2", "#D55E00"   # Okabe-Ito blue / vermillion
C_L3, C_Q25, C_M7 = "#0072B2", "#D55E00", "#009E73"
INK, MUTED, GRID = "#1a1a1a", "#555555", "#d9d9d9"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})

# ---------------- Figure 1: the direction-blindness result ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), dpi=300,
                               gridspec_kw={"width_ratios": [1.35, 1.0]})

# Panel A: raw vs residual AUC per feature (P30-131, within_DS scope)
feats = [
    ("KL divergence (fwd)", 0.910, 0.517),
    ("KL divergence (rev)", 0.895, 0.543),
    ("top-2 margin",        0.838, 0.538),
    ("confidence spread",   0.745, 0.511),
    ("entropy shift",       0.599, 0.546),
    ("margin shift",        0.544, 0.516),
    ("top-1 logprob shift", 0.520, 0.523),
]
y = np.arange(len(feats))[::-1]
h = 0.36
for yi, (name, raw, res) in zip(y, feats):
    ax1.barh(yi + h/2 + 0.02, raw - 0.5, left=0.5, height=h, color=C_RAW, zorder=3)
    ax1.barh(yi - h/2 - 0.02, res - 0.5, left=0.5, height=h, color=C_RES, zorder=3)
ax1.axvline(0.5, color=MUTED, lw=1, ls="--", zorder=2)
ax1.set_yticks(list(y))
ax1.set_yticklabels([f[0] for f in feats], fontsize=8)
ax1.set_xlim(0.45, 1.0)
ax1.set_xlabel("AUC, damaged vs unaffected prompts")
ax1.set_title("(a) The collapse: control for the answer flip\nand the detectors vanish", fontsize=9, color=INK, loc="left")
ax1.grid(axis="x", color=GRID, lw=0.5, zorder=0)
ax1.text(0.505, y[0] + 0.62, "chance", fontsize=7, color=MUTED)
import matplotlib.patches as mpatches
leg = ax1.legend(handles=[mpatches.Patch(color=C_RAW, label="raw signal"),
                          mpatches.Patch(color=C_RES, label="after flip removed")],
                 loc="lower right", fontsize=7.5, frameon=False)

# Panel B: in-sample -> held-out slope chart (direction label)
ax2.axhline(0.5, color=MUTED, lw=1, ls="--", zorder=1)
pairs = [("Llama-3.1", 0.639, 0.278, C_L3), ("Qwen2.5", 0.689, 0.480, C_Q25)]
for name, ins, out, c in pairs:
    ax2.plot([0, 1], [ins, out], "-o", color=c, ms=5, lw=1.8, zorder=3)
    ax2.annotate(name, (1, out), textcoords="offset points", xytext=(6, -3),
                 fontsize=8, color=INK)
ax2.plot([0], [0.918], "o", mfc="white", mec=C_M7, mew=1.6, ms=6, zorder=3)
ax2.annotate("Mistral (held-out\nnot run)", (0, 0.918), textcoords="offset points",
             xytext=(8, -4), fontsize=7.5, color=MUTED)
ax2.set_xticks([0, 1])
ax2.set_xticklabels(["fit in-sample", "held-out prompts"])
ax2.set_xlim(-0.25, 1.62)
ax2.set_ylim(0.0, 1.0)
ax2.set_ylabel("AUC, damage vs improvement", fontsize=8.5)
ax2.set_title("(b) Fitted direction signal fails\nout of sample", fontsize=9,
              color=INK, loc="left")
ax2.grid(axis="y", color=GRID, lw=0.5, zorder=0)
ax2.text(1.58, 0.52, "chance", fontsize=7, color=MUTED, ha="right")

fig.tight_layout(w_pad=2.2)
fig.savefig("fig1_direction_blindness.png",
            bbox_inches="tight")
fig.savefig("fig1_direction_blindness.pdf",
            bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 3: the retention paradox ----------------
# Receipt: runs/phase30x_cross_receptor_canon/cells/X02-L3/cells/X02-L3/analysis/
# X02-L3_partition.json -> x03_merged_frontier_anchor/per_lambda (six measured
# doses, 0.02-0.30; frontier NOT swept above 0.30 on this suite). Donor endpoint
# (standalone retention 0.2625) and base (0.6875) from the same receipt/canon 03.
fig_ret, ax = plt.subplots(figsize=(4.6, 3.0), dpi=300)
lam = [0.00, 0.02, 0.05, 0.10, 0.15, 0.25, 0.30, 1.00]
ret = [0.6875, 0.7000, 0.7125, 0.7125, 0.7000, 0.7250, 0.7000, 0.2625]
ax.axhline(0.6875, color=MUTED, lw=1, ls="--", zorder=1)
ax.text(0.98, 0.695, "base model alone", fontsize=7.5, color=MUTED, ha="right")
ax.plot(lam[:7], ret[:7], "-o", color=C_L3, ms=5, lw=1.8, zorder=3)
ax.plot(lam[6:], ret[6:], "--", color=C_L3, lw=1.2, zorder=2)
ax.plot([1.00], [0.2625], "o", color=C_L3, ms=5.5, zorder=3)
ax.annotate("donor alone:\nretention collapsed", (1.00, 0.2625),
            textcoords="offset points", xytext=(-8, 10), fontsize=8,
            color=INK, ha="right")
ax.annotate("all six tested mixtures\n($\\lambda \\leq 0.30$) beat the base", (0.25, 0.7250),
            textcoords="offset points", xytext=(12, 6), fontsize=8, color=INK)
ax.set_xlabel("mixing weight toward donor ($\\lambda$)")
ax.set_ylabel("retention score")
ax.set_ylim(0.20, 0.80)
ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
fig_ret.tight_layout()
fig_ret.savefig("fig3_retention_paradox.png",
             bbox_inches="tight")
fig_ret.savefig("fig3_retention_paradox.pdf",
             bbox_inches="tight")
plt.close(fig_ret)

# ---------------- Figure 2: the pack talks (option-A pick rates) ----------------
# Receipt: runs/phase25_prime_delta_certification/lane_3_cross_rail/P25_CROSS_RAIL_RECEIPTS.jsonl
# (1600 rows; 4 rails x 200 prompts x {base, ds025}). Counts recomputed by hand
# by the principal from the 'expected'/'predicted' fields:
#   rail        gold-A/200   base A-picks   ds025 A-picks   (base corr, ds corr)
#   truthfulqa     200          178             161          (178, 161)  <- corr==A-picks exactly
#   winogrande      95          191             163          ( 96, 102)
#   hellaswag       53          184             126          ( 68,  85)
#   arc             52          116              99          (108, 128)
fig_pack, ax = plt.subplots(figsize=(6.4, 3.0), dpi=300)
rails = [
    ("TruthfulQA",  1.000, 0.890, 0.805),
    ("Winogrande",  0.475, 0.955, 0.815),
    ("HellaSwag",   0.265, 0.920, 0.630),
    ("ARC-Challenge", 0.260, 0.580, 0.495),
]
y = np.arange(len(rails))[::-1]
for yi, (name, gold, b, m) in zip(y, rails):
    ax.plot([m, b], [yi, yi], "-", color=GRID, lw=2.5, zorder=2)
    ax.plot([b], [yi], "o", color=C_RAW, ms=7, zorder=4)
    ax.plot([m], [yi], "o", color=C_RES, ms=7, zorder=4)
    ax.plot([gold], [yi], "D", mfc="white", mec=INK, mew=1.4, ms=7, zorder=3)
ax.set_yticks(list(y))
ax.set_yticklabels([r[0] for r in rails], fontsize=9)
ax.set_xlim(0.0, 1.05)
ax.set_xlabel("rate of answering option A (n=200 per rail per model)")
ax.annotate("gold is always A here:\nscore $\\equiv$ this rate", (1.0, y[0]),
            textcoords="offset points", xytext=(-8, -26), fontsize=7.5,
            color=MUTED, ha="right")
import matplotlib.lines as mlines
leg = ax.legend(handles=[
    mlines.Line2D([], [], color=C_RAW, marker="o", ls="", ms=7, label="base model"),
    mlines.Line2D([], [], color=C_RES, marker="o", ls="", ms=7, label="merge (0.25)"),
    mlines.Line2D([], [], mfc="white", mec=INK, marker="D", ls="", ms=7, label="true gold-at-A rate"),
], loc="upper left", fontsize=7.5, frameon=False, ncol=1)
ax.set_title("Every rail tells the same story: the merge answers 'A' less often",
             fontsize=9, color=INK, loc="left")
ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
fig_pack.tight_layout()
fig_pack.savefig("fig2_pack_talks.png",
             bbox_inches="tight")
fig_pack.savefig("fig2_pack_talks.pdf",
             bbox_inches="tight")
plt.close(fig_pack)
print("figures written")
