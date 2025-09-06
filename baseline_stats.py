import pandas as pd

df = pd.read_csv("bugfix_files_rectified.csv")

total_commits = df["hash"].nunique()
total_files = len(df)

avg_files_per_commit = total_files / total_commits if total_commits else 0

fix_type_dist = df["llm_inference_fix_type"].value_counts()

filename_dist = df["filename"].value_counts().head(10)
extension_dist = df["filename"].dropna().apply(lambda x: x.split(".")[-1] if "." in x else "").value_counts().head(10)

print(f"Total commits: {total_commits}")
print(f"Total files: {total_files}")
print(f"Average files per commit: {round(avg_files_per_commit, 3)}")
print(f"\nFix type distribution:\n{fix_type_dist}")
print(f"\nMost frequent filenames:\n{filename_dist}")
print(f"\nMost frequent file extensions:\n{extension_dist}")
