import pandas as pd
import numpy as np

def main():
    df = pd.read_csv("bugfix_files_similarity.csv")

    df["semantic_class"] = df["semantic_similarity"].apply(lambda x: "minor" if float(x) >= 0.7 else "major")
    df["token_class"] = df["token_similarity"].apply(lambda x: "minor" if float(x) >= 0.7 else "major")

    df["classes_agree"] = np.where(df["semantic_class"].eq(df["token_class"]), "YES", "NO")

    df.to_csv("bugfix_files_classes.csv", index=False)

if __name__ == "__main__":
    main()
