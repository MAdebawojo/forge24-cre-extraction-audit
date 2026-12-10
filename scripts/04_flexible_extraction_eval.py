"""
Step 3: Evaluate flexible line-by-line code-vs-prose extraction recovery
on all Python-target rows that failed the Step 1 CRE baseline.
"""

import argparse
import keyword
import os
import re
import pandas as pd


DEFAULT_INPUT_CSV = "RQ3/inference_output_11_models_cre.csv"
RESULTS_DIR = "results"

PYTHON_KEYWORDS = set(keyword.kwlist)
FUNC_CALL_RE = re.compile(r"[A-Za-z0-9_]\(")
CAMEL_SNAKE_RE = re.compile(
    r"\b(?:[a-z]+(?:[A-Z][a-z0-9]*)+|[a-z0-9]+(?:_[a-z0-9]+)+)\b"
)
WORD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
OP_RE = re.compile(
    r"==|!=|<=|>=|//=|\*\*=|\+=|-=|\*=|/=|%=|//|\*\*|<<|>>|[=+\-*/%<>!&|^~]"
)
INLINE_CODE_RE = re.compile(r"`[^`]+`")
NUMBERED_LIST_RE = re.compile(r"^\d+\.\s")
INTRO_PREFIX_RE = re.compile(
    r"^(?:here is|this code|note:|explanation:|\[/inst\])", re.IGNORECASE
)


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


def score_line(line):
    """Score a single line using CodeTransBenchmark Table 1 heuristics."""
    stripped = line.strip()
    if not stripped:
        return 0

    score = 0
    if stripped.endswith(";"):
        score += 1
    if any(tok in stripped for tok in ("#", '"""', "//", "/*")):
        score += 1
    if any(ch in stripped for ch in "{}()[]"):
        score += 1
    score += len(FUNC_CALL_RE.findall(line))
    score += len(CAMEL_SNAKE_RE.findall(line))
    words = WORD_RE.findall(line)
    score += sum(1 for w in words if w in PYTHON_KEYWORDS)
    score += len(OP_RE.findall(line))
    if line.startswith("  ") or line.startswith("\t"):
        score += 1

    score -= 2 * len(INLINE_CODE_RE.findall(line))
    if stripped.startswith("- ") or stripped.startswith("* "):
        score -= 5
    if NUMBERED_LIST_RE.match(stripped):
        score -= 5
    if INTRO_PREFIX_RE.match(stripped):
        score -= 20

    return score


def flexible_extract(raw_output):
    """Extract Python code lines from raw model output using line-by-line scoring."""
    if not isinstance(raw_output, str):
        return ""
    kept_lines = []
    for line in raw_output.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            continue
        if score_line(line) > 0:
            cleaned = line.replace("[/INST]", "")
            if cleaned.strip():
                kept_lines.append(cleaned)
    return "\n".join(kept_lines).strip()


def main():
    parser = argparse.ArgumentParser(description="Run Step 3 flexible extraction recovery.")
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_CSV,
        help="Path to RQ3/inference_output_11_models_cre.csv from the FORGE '24 repo.",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(args.input)
    df_py = df[df["target_language"] == "Python"].copy().reset_index(drop=True)

    cre_passed = []
    for _, row in df_py.iterrows():
        combined = str(row["prompt_template"]) + str(row["new_tokens_from_inference_output"])
        ok, _ = try_compile(extract_source_code(combined))
        cre_passed.append(ok)
    df_py["cre_passed"] = cre_passed

    df_fail = df_py[~df_py["cre_passed"]].copy()
    df_fail["flex_recovered"] = [
        try_compile(flexible_extract(raw))[0]
        for raw in df_fail["new_tokens_from_inference_output"]
    ]

    step3_rows = []
    for model_name, grp in df_py.groupby("name", sort=True):
        total = len(grp)
        cre_fail = int((~grp["cre_passed"]).sum())
        recovered = int(df_fail[df_fail["name"] == model_name]["flex_recovered"].sum()) if cre_fail > 0 else 0
        recovery_rate = (recovered / cre_fail * 100.0) if cre_fail > 0 else 0.0
        new_fail_rate = ((cre_fail - recovered) / total) * 100.0
        step3_rows.append(
            {
                "model_name": model_name,
                "cre_compile_fail": cre_fail,
                "recovered_by_flexible_extraction": recovered,
                "recovery_rate_pct": round(recovery_rate, 2),
                "new_compile_fail_rate_pct": round(new_fail_rate, 2),
            }
        )

    df_step3 = pd.DataFrame(step3_rows)
    step3_path = os.path.join(RESULTS_DIR, "step3_flexible_recovery.csv")
    df_step3.to_csv(step3_path, index=False)

    print("=== Step 3: Flexible Extraction Recovery ===")
    print(df_step3.to_string(index=False))
    total_fail = int(df_step3["cre_compile_fail"].sum())
    total_rec = int(df_step3["recovered_by_flexible_extraction"].sum())
    total_samples = len(df_py)
    print(
        f"\nOverall: cre_compile_fail={total_fail}, recovered={total_rec} "
        f"({(total_rec / total_fail * 100) if total_fail else 0:.2f}%), "
        f"new_compile_fail={total_fail - total_rec} ({(total_fail - total_rec) / total_samples * 100:.2f}%)"
    )


if __name__ == "__main__":
    main()
