"""
Step 5: Generate publication-quality figures from the derived CSVs in results/.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


STEP1_CSV = "results/step1_baseline_cre.csv"
STEP2_CSV = "results/step2_manual_audit_100.csv"
STEP3_CSV = "results/step3_flexible_recovery.csv"
FIGURES_DIR = "figures"


def style_axes(ax):
    """Apply clean publication styling to a matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax.set_axisbelow(True)


def plot_cre_vs_flexible(df1, df3, out_path):
    """Chart 1: Grouped horizontal bar chart comparing CRE vs Flexible Extraction failure rates."""
    merged = pd.merge(df1, df3, on="model_name").sort_values(
        "compile_fail_rate_pct", ascending=True
    )

    y = np.arange(len(merged))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    style_axes(ax)

    ax.barh(
        y + height / 2,
        merged["compile_fail_rate_pct"],
        height=height,
        label="CRE Baseline (Regex)",
        color="#d95f02",
        zorder=3,
    )
    ax.barh(
        y - height / 2,
        merged["new_compile_fail_rate_pct"],
        height=height,
        label="Flexible Extraction (Line Heuristic)",
        color="#1b9e77",
        zorder=3,
    )

    for i, (_, row) in enumerate(merged.iterrows()):
        cre_val = row["compile_fail_rate_pct"]
        flex_val = row["new_compile_fail_rate_pct"]
        delta = cre_val - flex_val

        ax.text(
            cre_val + 1.0,
            i + height / 2,
            f"{cre_val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#9e3d00",
        )
        flex_label = f"{flex_val:.1f}%"
        if delta >= 0.5:
            flex_label += f"  (-{delta:.1f} pp)"
        ax.text(
            flex_val + 1.0,
            i - height / 2,
            flex_label,
            va="center",
            ha="left",
            fontsize=8.5,
            color="#0f6b50",
            fontweight="bold" if delta >= 2.0 else "normal",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(merged["model_name"], fontsize=9.5)
    ax.set_xlabel("Python Compile Failure Rate (%)", fontsize=10.5)
    ax.set_xlim(0, 116)
    ax.set_title(
        "Python Compile Failure Rate: CRE Baseline vs. Flexible Extraction (N = 764 per model)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def categorize_type_b_note(note):
    """Group Type B manual audit notes into clean root-cause categories."""
    s = str(note).lower()
    if "extra fence" in s or "prose" in s:
        return "[/INST] + prose (extra fence)"
    if "missing closing fence" in s:
        return "Missing closing ``` fence"
    if "[/inst] prefix leak" in s:
        return "[/INST] prefix leak"
    return "Other format artifact"


def plot_manual_audit(df2, out_path):
    """Chart 2: Two-panel figure of the 100-sample manual audit (Type A vs Type B + sub-causes)."""
    ct = pd.crosstab(df2["name"], df2["manual_label"])
    for col in ("Type_A_Code_Error", "Type_B_Format_Artifact"):
        if col not in ct.columns:
            ct[col] = 0
    ct["total"] = ct["Type_A_Code_Error"] + ct["Type_B_Format_Artifact"]
    ct = ct.sort_values("total", ascending=True)

    type_b_df = df2[df2["manual_label"] == "Type_B_Format_Artifact"].copy()
    type_b_df["subcause"] = type_b_df["notes"].apply(categorize_type_b_note)
    sub_counts = type_b_df["subcause"].value_counts().sort_values(ascending=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    style_axes(ax1)
    y1 = np.arange(len(ct))
    ax1.barh(
        y1,
        ct["Type_A_Code_Error"],
        label="Type A: Code Error (75%)",
        color="#386cb0",
        zorder=3,
    )
    ax1.barh(
        y1,
        ct["Type_B_Format_Artifact"],
        left=ct["Type_A_Code_Error"],
        label="Type B: Format/Extraction Artifact (25%)",
        color="#f0027f",
        zorder=3,
    )

    for i, (_, row) in enumerate(ct.iterrows()):
        tot = int(row["total"])
        tb = int(row["Type_B_Format_Artifact"])
        lbl = f"n={tot}" + (f" ({tb} Type B)" if tb > 0 else "")
        ax1.text(tot + 0.5, i, lbl, va="center", ha="left", fontsize=8.5)

    ax1.set_yticks(y1)
    ax1.set_yticklabels(ct.index, fontsize=9)
    ax1.set_xlabel("Audited Failed Samples (N = 100)", fontsize=10)
    ax1.set_xlim(0, ct["total"].max() + 9)
    ax1.set_title("Manual Audit by Model (Type A vs. Type B)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.5)

    style_axes(ax2)
    y2 = np.arange(len(sub_counts))
    ax2.barh(y2, sub_counts.values, color="#f0027f", alpha=0.85, height=0.5, zorder=3)
    for i, val in enumerate(sub_counts.values):
        pct = val / len(type_b_df) * 100 if len(type_b_df) else 0
        ax2.text(
            val + 0.3,
            i,
            f"{val} ({pct:.0f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels(sub_counts.index, fontsize=9.5)
    ax2.set_xlabel("Number of Type B Samples (n = 25)", fontsize=10)
    ax2.set_xlim(0, sub_counts.max() + 3.5)
    ax2.set_title("Root Causes of Type B Artifacts", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_cre_failure_breakdown(df1, out_path):
    """Chart 3: Stacked bar of Step 1 failures split into Regex None vs Post-Extraction Compile Fail."""
    df_plot = df1.copy()
    df_plot["extracted_compile_fail"] = df_plot["compile_fail"] - df_plot["regex_none_count"]
    df_plot = df_plot.sort_values("compile_fail", ascending=True)

    y = np.arange(len(df_plot))
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    style_axes(ax)

    ax.barh(
        y,
        df_plot["regex_none_count"],
        label="Regex Returned None (427 total)",
        color="#e7298a",
        zorder=3,
    )
    ax.barh(
        y,
        df_plot["extracted_compile_fail"],
        left=df_plot["regex_none_count"],
        label="Extracted Code Failed compile() (1,996 total)",
        color="#7570b3",
        zorder=3,
    )

    for i, (_, row) in enumerate(df_plot.iterrows()):
        tot = int(row["compile_fail"])
        rn = int(row["regex_none_count"])
        lbl = f"{tot}" + (f" ({rn} None)" if rn > 0 else "")
        ax.text(tot + 8, i, lbl, va="center", ha="left", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["model_name"], fontsize=9.5)
    ax.set_xlabel("Number of Failed Samples (out of 764 per model)", fontsize=10.5)
    ax.set_xlim(0, 880)
    ax.set_title(
        "Step 1 CRE Failure Breakdown: Regex Extraction Misses vs. Compile Errors",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df1 = pd.read_csv(STEP1_CSV)
    df2 = pd.read_csv(STEP2_CSV)
    df3 = pd.read_csv(STEP3_CSV)

    out1 = os.path.join(FIGURES_DIR, "cre_vs_flexible_fail_rate.png")
    out2 = os.path.join(FIGURES_DIR, "manual_audit_type_a_vs_b.png")
    out3 = os.path.join(FIGURES_DIR, "cre_failure_breakdown.png")

    plot_cre_vs_flexible(df1, df3, out1)
    plot_manual_audit(df2, out2)
    plot_cre_failure_breakdown(df1, out3)

    print("Generated figures:")
    for p in (out1, out2, out3):
        print(f"  - {p} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
