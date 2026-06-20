import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "sample_test_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def calculate_yield(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["Lot_ID", "Wafer_ID"])
        .agg(
            Total_Tests=("Result", "count"),
            Pass_Count=("Result", lambda x: (x == "PASS").sum()),
            Fail_Count=("Result", lambda x: (x == "FAIL").sum()),
        )
        .reset_index()
    )
    summary["Yield_%"] = (summary["Pass_Count"] / summary["Total_Tests"] * 100).round(2)
    return summary

def failure_bin_summary(df: pd.DataFrame) -> pd.DataFrame:
    fail_df = df[df["Result"] == "FAIL"]
    return (
        fail_df.groupby("Failure_Bin")
        .size()
        .reset_index(name="Fail_Count")
        .sort_values("Fail_Count", ascending=False)
    )

def generate_charts(yield_summary: pd.DataFrame, fail_summary: pd.DataFrame) -> None:
    lot_yield = (
        yield_summary.groupby("Lot_ID")["Yield_%"]
        .mean()
        .reset_index()
        .sort_values("Lot_ID")
    )
    plt.figure(figsize=(8, 5))
    plt.bar(lot_yield["Lot_ID"], lot_yield["Yield_%"])
    plt.title("Average Yield by Lot")
    plt.xlabel("Lot ID")
    plt.ylabel("Yield (%)")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "yield_by_lot.png")
    plt.close()

    if not fail_summary.empty:
        plt.figure(figsize=(9, 5))
        plt.bar(fail_summary["Failure_Bin"], fail_summary["Fail_Count"])
        plt.xticks(rotation=30, ha="right")
        plt.title("Top Failure Bins")
        plt.xlabel("Failure Bin")
        plt.ylabel("Fail Count")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "failure_pareto.png")
        plt.close()

def main():
    df = pd.read_csv(DATA_FILE)

    total_tests = len(df)
    pass_count = (df["Result"] == "PASS").sum()
    fail_count = (df["Result"] == "FAIL").sum()
    overall_yield = round(pass_count / total_tests * 100, 2)

    yield_summary = calculate_yield(df)
    fail_summary = failure_bin_summary(df)

    yield_summary.to_csv(OUTPUT_DIR / "yield_summary.csv", index=False)
    fail_summary.to_csv(OUTPUT_DIR / "failure_bin_summary.csv", index=False)
    generate_charts(yield_summary, fail_summary)

    report = f"""Semiconductor Test Data Analysis Report

Total tests analyzed: {total_tests}
Pass count: {pass_count}
Fail count: {fail_count}
Overall yield: {overall_yield}%

Top failure bins:
{fail_summary.head(5).to_string(index=False)}

Output files:
- outputs/yield_summary.csv
- outputs/failure_bin_summary.csv
- outputs/yield_by_lot.png
- outputs/failure_pareto.png
"""
    (OUTPUT_DIR / "summary_report.txt").write_text(report)
    print(report)

if __name__ == "__main__":
    main()