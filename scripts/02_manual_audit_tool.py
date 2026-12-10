"""
Step 2: Interactive CLI tool for manually labeling the 100-sample failure audit
into Type_A_Code_Error vs. Type_B_Format_Artifact. Resumable after every entry.
"""

import os
import re
import pandas as pd


CSV_PATH = "results/step2_manual_audit_100.csv"
LABELS = {"a": "Type_A_Code_Error", "b": "Type_B_Format_Artifact"}


def get_error_line(err_msg):
    m = re.search(r"line (\d+)", str(err_msg))
    return int(m.group(1)) if m else None


def format_code(text, err_line=None, full=False):
    if pd.isna(text) or not str(text).strip():
        return "  <EMPTY / NONE>"
    lines = str(text).splitlines()
    if full or len(lines) <= 40:
        indices = range(len(lines))
    elif err_line and err_line > 30:
        start = max(10, err_line - 15)
        end = min(len(lines), err_line + 15)
        indices = list(range(10)) + [-1] + list(range(start, end))
    else:
        indices = range(40)

    out = []
    for i in indices:
        if i == -1:
            out.append("  ... (skipped lines; press [f] for full view) ...")
            continue
        marker = ">>>" if (err_line and i + 1 == err_line) else "   "
        out.append(f"{marker} {i+1:3d} | {lines[i]}")
    if not full and len(lines) > 40 and (not err_line or err_line <= 30):
        out.append(f"  ... ({len(lines) - 40} more lines; press [f] for full view)")
    return "\n".join(out)


def main():
    df = pd.read_csv(CSV_PATH)
    df["manual_label"] = df["manual_label"].astype("object")
    df["notes"] = df["notes"].astype("object")

    for idx, row in df.iterrows():
        if pd.notna(row["manual_label"]) and str(row["manual_label"]).strip():
            continue

        full_view = False
        err_line = get_error_line(row["compile_error_msg"])

        while True:
            os.system("cls" if os.name == "nt" else "clear")
            done = df["manual_label"].notna().sum()
            print(f"=== SAMPLE {idx + 1}/{len(df)} | Progress: {done}/{len(df)} ===")
            print(f"Model: {row['name']} | Source: {row['source_language']} | ID: {row['translation_output_id']}")
            print(f"Error: {row['compile_error_msg']}\n")

            print("--- CRE EXTRACTED CODE ---")
            print(format_code(row["cre_extracted_code"], err_line=err_line, full=full_view))
            print("\n--- RAW OUTPUT ---")
            print(format_code(row["raw_output"], full=full_view))

            choice = input(
                "\n[a] Type_A_Code_Error | [b] Type_B_Format_Artifact | [f] Toggle Full | [s] Skip | [q] Quit: "
            ).strip().lower()
            if choice == "q":
                print("Saved and exited.")
                raise SystemExit
            if choice == "f":
                full_view = not full_view
                continue
            if choice == "s":
                break
            if choice in LABELS:
                note = input("Short note (optional, Enter to skip): ").strip()
                df.at[idx, "manual_label"] = LABELS[choice]
                df.at[idx, "notes"] = note
                df.to_csv(CSV_PATH, index=False)
                break

    print("\nAll 100 samples labeled!")
    print(df["manual_label"].value_counts())


if __name__ == "__main__":
    main()
