"""
Step 2b: Summarize the completed 100-sample manual audit by model,
source language, and Type B format-artifact root cause.
"""

import pandas as pd


CSV_PATH = "results/step2_manual_audit_100.csv"


def main():
    df = pd.read_csv(CSV_PATH)

    model_breakdown = pd.crosstab(df["name"], df["manual_label"], margins=True)
    model_breakdown["Type_B_%"] = (
        model_breakdown.get("Type_B_Format_Artifact", 0) / model_breakdown["All"] * 100
    ).round(1)
    print("=== Per-Model Breakdown ===")
    print(model_breakdown.to_string())

    lang_breakdown = pd.crosstab(df["source_language"], df["manual_label"], margins=True)
    lang_breakdown["Type_B_%"] = (
        lang_breakdown.get("Type_B_Format_Artifact", 0) / lang_breakdown["All"] * 100
    ).round(1)
    print("\n=== Per-Source-Language Breakdown ===")
    print(lang_breakdown.to_string())

    print("\n=== Type B Notes ===")
    print(
        df[df["manual_label"] == "Type_B_Format_Artifact"]["notes"]
        .fillna("(no note)")
        .value_counts()
        .to_string()
    )


if __name__ == "__main__":
    main()
