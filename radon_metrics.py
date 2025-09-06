import pandas as pd
from radon.metrics import mi_visit, mi_parameters
from radon.complexity import cc_visit
import matplotlib.pyplot as plt

def compute_metrics(source: str):
    if not isinstance(source, str) or not source.strip():
        return (0, 0, 0)
    
    try:
        mi_score = mi_visit(source, True)
        
        blocks = cc_visit(source)
        cc_total = sum(b.complexity for b in blocks)
        
        loc_total = sum(1 for line in source.splitlines() if line.strip())

        return (mi_score, cc_total, loc_total)
    except Exception:
        return (0, 0, 0)

def save_plots(series, metric_name, file_name):
    s = series.dropna().astype(float)
    counts = {"Decreased": (s < 0).sum(), "Unchanged": (s == 0).sum(), "Increased": (s > 0).sum()}

    plt.figure()
    plt.bar(list(counts.keys()), list(counts.values()))
    plt.title(f"{metric_name}")
    plt.ylabel("Files")
    plt.tight_layout()
    plt.savefig(file_name, dpi=160)
    plt.close()

def main():
    df = pd.read_csv("bugfix_files_rectified.csv")

    df[["mi_before", "cc_before", "loc_before"]] = df["source_before"].apply(
        lambda code: pd.Series(compute_metrics(code))
    )
    df[["mi_after", "cc_after", "loc_after"]] = df["source_current"].apply(
        lambda code: pd.Series(compute_metrics(code))
    )

    df["mi_change"] = df["mi_after"] - df["mi_before"]
    df["cc_change"] = df["cc_after"] - df["cc_before"]
    df["loc_change"] = df["loc_after"] - df["loc_before"]

    df.to_csv("bugfix_files_rectified_metrics.csv", index=False)
    print("Wrote bugfix_files_rectified_metrics.csv")

    save_plots(df["mi_change"],  "Maintainability Index",  "mi_change_bar.png")
    save_plots(df["cc_change"],  "Cyclomatic Complexity",  "cc_change_bar.png")
    save_plots(df["loc_change"], "Lines of Code", "loc_change_bar.png")

if __name__ == "__main__":
    main()
