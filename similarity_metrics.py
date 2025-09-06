import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaModel
import sacrebleu
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

def get_embedding(text, tokenizer, model, device):
    if not isinstance(text, str) or not text.strip():
        return np.zeros((768,))

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

    return emb

def compute_bleu(before, after):
    if not isinstance(before, str) or not isinstance(after, str) or not before.strip() or not after.strip():
        return 0.0
        
    bleu = sacrebleu.corpus_bleu([after], [[before]])
    return bleu.score / 100.0

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
    model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)

    df = pd.read_csv("bugfix_files_rectified_metrics.csv")

    semantic_sims, token_sims = [], []

    for _, row in df.iterrows():
        emb_before = get_embedding(row.get("source_before", ""), tokenizer, model, device)
        emb_after  = get_embedding(row.get("source_current", ""), tokenizer, model, device)

        cos_sim = cosine_similarity([emb_before], [emb_after])[0][0]
        semantic_sims.append(cos_sim)

        bleu_sim = compute_bleu(str(row.get("source_before", "")), str(row.get("source_current", "")))
        token_sims.append(bleu_sim)

    df["semantic_similarity"] = semantic_sims
    df["token_similarity"] = token_sims
    df.to_csv("bugfix_files_similarity.csv", index=False)

    plt.figure(figsize=(6,6))
    plt.scatter(df["semantic_similarity"], df["token_similarity"], alpha=0.6)
    plt.xlabel("Semantic Similarity (CodeBERT)")
    plt.ylabel("Token Similarity (BLEU)")
    plt.title("Semantic vs Token Similarity for Bug-Fix Commits")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("similarity_scatter.png", dpi=160)
    plt.close()

if __name__ == "__main__":
    main()