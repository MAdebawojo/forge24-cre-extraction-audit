# FORGE '24 CRE Extraction Audit (Python Target)

A focused replication and construct-validity audit of the **CRE (Controlled Prompt + Regex Extraction)** pipeline from Macedo et al. (FORGE '24), evaluating all **8,404** Python-target translations across all **11** open-weight LLMs (`764` samples per model).

## Key Findings

1. **CRE Baseline Failure Rate (`28.83%`):** Under the exact `extract_source_code()` regex from [RISElabQueens/forge24-code-translation](https://github.com/RISElabQueens/forge24-code-translation) (`RQ4/rq4_metrics_analysis.ipynb`), **2,423 / 8,404** Python translations fail syntax compilation (`compile()`), including **427** where the regex returns `None` and **100.00% (`764 / 764`)** for `Mixtral-8x7B-Instruct-v0.1`.
2. **Manual Audit (`N = 100` Stratified Sample):** **25% (`25 / 100`)** of sampled failures are **Type B (Format/Extraction Artifacts)** rather than broken code (`Type A: 75%`), driven by `[/INST]` prompt-template leakage (`10`), missing closing ```` ``` ```` fences (`8`), and prose + extra opening fences (`7`).
3. **Flexible Extraction Recovery (`19.89%`):** Applying a line-level code-vs-prose scoring heuristic to `new_tokens_from_inference_output` recovers **482 / 2,423** failed samples—including **440 / 764 (`57.59%`)** for Mixtral—lowering the overall compile failure rate from **28.83% to 23.10%**. Moreover, **245 / 427 (`57.4%`)** of the `Regex returned None` cases compile cleanly when extracted without requiring a closing fence.

   The flexible extraction method adapts the line-level code-vs-prose heuristic described in **_CodeTransBenchmark: Evaluating LLM-based Code Translation and Repair Across Programming Languages_** by Vera Kowalczuk, Oliver Weißl, Severin Kacianka, and Andrea Stocco.

![CRE Baseline vs Flexible Extraction Failure Rate](figures/cre_vs_flexible_fail_rate.png)

## Summary Results (Python Target, `N = 764` per Model)

| Model | CRE Fail (`n`) | CRE Fail (`%`) | Regex `None` | Recovered (`n`) | Recovery (`%`) | Flexible Fail (`%`) |
|---|---:|---:|---:|---:|---:|---:|
| CodeLlama-13b-Instruct-hf | 155 | 20.29 | 6 | 3 | 1.94 | 19.90 |
| CodeLlama-34b-Instruct-hf | 455 | 59.55 | 6 | 3 | 0.66 | 59.16 |
| CodeLlama-7b-Instruct-hf | 261 | 34.16 | 5 | 1 | 0.38 | 34.03 |
| Magicoder-CL-7B | 90 | 11.78 | 28 | 21 | 23.33 | 9.03 |
| Magicoder-S-CL-7B | 30 | 3.93 | 5 | 1 | 3.33 | 3.80 |
| Mixtral-8x7B-Instruct-v0.1 | 764 | 100.00 | 339 | 440 | 57.59 | 42.41 |
| WizardCoder-1B-V1.0 | 312 | 40.84 | 13 | 6 | 1.92 | 40.05 |
| WizardCoder-3B-V1.0 | 73 | 9.55 | 17 | 5 | 6.85 | 8.90 |
| WizardCoder-Python-13B-V1.0 | 54 | 7.07 | 4 | 2 | 3.70 | 6.81 |
| WizardCoder-Python-34B-V1.0 | 74 | 9.69 | 1 | 0 | 0.00 | 9.69 |
| WizardCoder-Python-7B-V1.0 | 155 | 20.29 | 3 | 0 | 0.00 | 20.29 |
| **Total / Overall** | **2,423** | **28.83** | **427** | **482** | **19.89** | **23.10** |

## Repository Structure

```text
forge24-cre-extraction-audit/
├── README.md
├── requirements.txt
├── scripts/
│   ├── 01_baseline_cre_eval.py         # Replicates CRE regex + compile() baseline
│   ├── 02_manual_audit_tool.py         # Interactive CLI tool for 100-sample audit
│   ├── 03_summarize_manual_audit.py    # Summarizes Type A vs. Type B breakdown
│   ├── 04_flexible_extraction_eval.py  # Line-level heuristic recovery evaluation
│   └── 05_plot_results.py              # Generates all figures from results/
├── results/
│   ├── step1_baseline_cre.csv
│   ├── step2_manual_audit_100.csv
│   └── step3_flexible_recovery.csv
└── figures/
    ├── cre_vs_flexible_fail_rate.png
    ├── manual_audit_type_a_vs_b.png
    └── cre_failure_breakdown.png
```

## Reproduction

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# 1. Summarize the included 100-sample manual audit and regenerate figures
python scripts/03_summarize_manual_audit.py
python scripts/05_plot_results.py

# 2. (Optional) Re-run from the included FORGE '24 CRE dataset (RQ3/inference_output_11_models_cre.csv)
python scripts/01_baseline_cre_eval.py
python scripts/04_flexible_extraction_eval.py
```

## Original Dataset & Citation

Derived from the replication package at [github.com/RISElabQueens/forge24-code-translation](https://github.com/RISElabQueens/forge24-code-translation):

> M. Macedo, Y. Tian, F. Cogo, and B. Adams, *"Exploring the Impact of the Output Format on the Evaluation of Large Language Models for Code Translation,"* in **FORGE**, 2024.
