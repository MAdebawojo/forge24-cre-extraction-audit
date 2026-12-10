"""
Step 1: Replicate the FORGE '24 CRE (Controlled Prompt + Regex Extraction) baseline
on all Python-target translations across all 11 models, and optionally generate
the 100-sample stratified manual audit sheet.
"""

import argparse
import os
import re
import numpy as np
import pandas as pd


RANDOM_SEED = 42
DEFAULT_INPUT_CSV = "RQ3/inference_output_11_models_cre.csv"
RESULTS_DIR = "results"


def extract_source_code(text):
    """Exact CRE regex extraction function from FORGE '24 rq4_metrics_analysis.ipynb."""
    pattern = re.compile(
        r"Response:?.*?```(?:java|cpp|csharp|python|c|go|C\+\+|Java|Python|C#|C|Go)?\s*(.+?)\s*```",
        re.DOTALL,
    )
    match = pattern.search(text)
    if match:
        return match.group(1).strip()
    return None


def try_compile(code):
    """Compile Python code string. Returns (True, '') or (False, error_msg)."""
    if code is None:
        return False, "ExtractionFailed: Regex returned None"
    if not code.strip():
        return False, "ExtractionFailed: Empty extracted code"
    try:
        compile(code, "<string>", "exec")
        return True, ""
    except (SyntaxError, IndentationError, ValueError, TypeError) as exc:
        return False, f"{type(exc).__name__}: {exc}"


def proportional_stratified_sample(df_fail, total_n=100, random_state=RANDOM_SEED):
    """Draw a proportional stratified sample across models using largest-remainder allocation."""
    total_fail = len(df_fail)
    if total_fail <= total_n:
        return df_fail.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    counts = df_fail["name"].value_counts().sort_index()
    exact_quotas = (counts / total_fail) * total_n
    alloc = np.floor(exact_quotas).astype(int)
    remainders = (exact_quotas - alloc).sort_values(ascending=False)

    deficit = total_n - int(alloc.sum())
    for model_name in remainders.index[:deficit]:
        alloc[model_name] += 1

    sampled_parts = []
    for model_name, n_take in alloc.items():
        if n_take > 0:
            model_rows = df_fail[df_fail["name"] == model_name]
            sampled_parts.append(
                model_rows.sample(n=int(n_take), random_state=random_state)
            )
    return pd.concat(sampled_parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Run Step 1 CRE baseline evaluation.")
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_CSV,
        help="Path to RQ3/inference_output_11_models_cre.csv from the FORGE '24 repo.",
    )
    parser.add_argument(
        "--write-audit-sample",
        action="store_true",
        help="Regenerate results/step2_manual_audit_100.csv (skipped if not set).",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(args.input)
    df_py = df[df["target_language"] == "Python"].copy().reset_index(drop=True)
    print(f"Loaded {len(df)} total rows; filtered to {len(df_py)} Python rows across {df_py['name'].nunique()} models.\n")

    extracted_codes, compile_passed, compile_errors, regex_none_flags = [], [], [], []
    for _, row in df_py.iterrows():
        combined_text = str(row["prompt_template"]) + str(row["new_tokens_from_inference_output"])
        extracted = extract_source_code(combined_text)
        is_none = extracted is None
        ok, err_msg = try_compile(extracted)

        extracted_codes.append("" if is_none else extracted)
        compile_passed.append(ok)
        compile_errors.append(err_msg)
        regex_none_flags.append(is_none)

    df_py["cre_extracted_code"] = extracted_codes
    df_py["compile_passed"] = compile_passed
    df_py["compile_error_msg"] = compile_errors
    df_py["regex_none"] = regex_none_flags

    step1_rows = []
    for model_name, grp in df_py.groupby("name", sort=True):
        total = len(grp)
        none_cnt = int(grp["regex_none"].sum())
        pass_cnt = int(grp["compile_passed"].sum())
        fail_cnt = total - pass_cnt
        step1_rows.append(
            {
                "model_name": model_name,
                "total_samples": total,
                "regex_none_count": none_cnt,
                "compile_pass": pass_cnt,
                "compile_fail": fail_cnt,
                "compile_fail_rate_pct": round((fail_cnt / total) * 100.0, 2),
            }
        )

    df_step1 = pd.DataFrame(step1_rows)
    step1_path = os.path.join(RESULTS_DIR, "step1_baseline_cre.csv")
    df_step1.to_csv(step1_path, index=False)

    print("=== Step 1: CRE Baseline (Python target, all 11 models) ===")
    print(df_step1.to_string(index=False))
    print(
        f"\nOverall: total={len(df_py)}, regex_none={int(df_py['regex_none'].sum())}, "
        f"compile_pass={int(df_py['compile_passed'].sum())}, "
        f"compile_fail={int((~df_py['compile_passed']).sum())} "
        f"({(~df_py['compile_passed']).mean() * 100:.2f}%)"
    )

    if args.write_audit_sample:
        df_fail = df_py[~df_py["compile_passed"]].copy().reset_index(drop=True)
        df_sample = proportional_stratified_sample(df_fail, total_n=100, random_state=RANDOM_SEED)
        df_step2 = pd.DataFrame(
            {
                "translation_output_id": df_sample["translation_output_id"],
                "sample_id": df_sample["sample_id"],
                "name": df_sample["name"],
                "source_language": df_sample["source_language"],
                "compile_error_msg": df_sample["compile_error_msg"],
                "cre_extracted_code": df_sample["cre_extracted_code"],
                "raw_output": df_sample["new_tokens_from_inference_output"],
                "manual_label": "",
                "notes": "",
            }
        )
        step2_path = os.path.join(RESULTS_DIR, "step2_manual_audit_100.csv")
        df_step2.to_csv(step2_path, index=False)
        print(f"Saved 100-row stratified audit sample to {step2_path}")


if __name__ == "__main__":
    main()
