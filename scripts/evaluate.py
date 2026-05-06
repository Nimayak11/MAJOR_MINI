import argparse
import json
import os
import unicodedata
from collections import Counter

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import ProjectionHead

def ipa_similarity(ipa1, ipa2):
    
    if not ipa1 or not ipa2:
        return 0.0
    
    # Normalize Unicode to ensure 'and' matches 'and'
    s1_str = unicodedata.normalize('NFC', ipa1)
    s2_str = unicodedata.normalize('NFC', ipa2)
    
    # 1. Jaccard Overlap
    set1, set2 = set(s1_str), set(s2_str)
    jaccard = len(set1 & set2) / len(set1 | set2)

    # 2. Positional Match
    matches = sum(1 for a, b in zip(s1_str, s2_str) if a == b)
    positional = matches / max(len(s1_str), len(s2_str))

    return 0.3 * jaccard + 0.7 * positional

def load_data(dataset_path: str, embeddings_path: str):
    with open(dataset_path, encoding="utf-8") as f:
        records = json.load(f)
    embeddings = torch.load(embeddings_path, map_location="cpu")
    valid = [
        r for r in records
        if r.get("ipa") and r.get("embedding_key")
        and r["embedding_key"] in embeddings
    ]
    return valid, embeddings

def get_projected(records, embeddings, model, device):
    raw_list, proj_list = [], []
    model.eval()
    with torch.no_grad():
        for r in tqdm(records, desc="Projecting Embeddings"):
            raw = embeddings[r["embedding_key"]].float().unsqueeze(0).to(device)
            # Normalize projection for direct cosine comparison
            proj = F.normalize(model(raw), dim=1)
            raw_list.append(raw.squeeze().cpu().numpy())
            proj_list.append(proj.squeeze().cpu().numpy())
    return np.array(raw_list), np.array(proj_list)

def eval_cosine_vs_ipa(records, proj_np, out_dir, sample_size=1000):
    N = len(records)
    indices = np.random.choice(N, min(sample_size, N), replace=False)
    cos_vals, ipa_vals = [], []

    for i in tqdm(range(len(indices)), desc="Correlating Space"):
        for j in range(i + 1, len(indices)):
            idx_i, idx_j = indices[i], indices[j]
            cos = float(np.dot(proj_np[idx_i], proj_np[idx_j]))
            ipa = ipa_similarity(records[idx_i]["ipa"], records[idx_j]["ipa"])
            cos_vals.append(cos)
            ipa_vals.append(ipa)

    r = float(np.corrcoef(cos_vals, ipa_vals)[0, 1])
    
    plt.figure(figsize=(8, 6))
    plt.scatter(ipa_vals, cos_vals, alpha=0.3, s=5, c='blue')
    plt.xlabel("Phonetic Similarity (IPA)")
    plt.ylabel("Latent Cosine Similarity")
    plt.title(f"Acoustic-Phonetic Alignment (Pearson r={r:.3f})")
    plt.savefig(os.path.join(out_dir, "similarity_correlation.png"), dpi=150)
    plt.close()
    
    print(f" Pearson r: {r:.4f}")
    return r

def eval_tsne(records, raw_np, proj_np, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    
    sample_limit = min(3000, len(records))
    indices = np.random.choice(len(records), sample_limit, replace=False)
    
    for ax, emb_full, title in zip(axes, [raw_np, proj_np], ["Raw XLSR", "Projected Space"]):
        emb = emb_full[indices]
        reduced = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(emb)
        
        for lang, color, marker in [('hi', 'orange', 'o'), ('ur', 'blue', '^')]:
            mask = [i for i, idx in enumerate(indices) if records[idx]['lang'] == lang]
            ax.scatter(reduced[mask, 0], reduced[mask, 1], c=color, marker=marker, 
                       label=f"{lang.upper()}", alpha=0.5, s=25)
        ax.set_title(title, fontweight="bold")
        ax.legend()
    
    plt.savefig(os.path.join(out_dir, "tsne_convergence.png"), dpi=150)
    plt.close()
    print(f" t-SNE plot saved to {out_dir}")

def _purity(true_labels, pred_labels):
    """Calculate clustering purity."""
    from collections import Counter
    total = len(true_labels)
    correct = 0
    for cluster_id in set(pred_labels):
        cluster_indices = [i for i, pred in enumerate(pred_labels) if pred == cluster_id]
        cluster_true_labels = [true_labels[i] for i in cluster_indices]
        most_common = Counter(cluster_true_labels).most_common(1)[0][1]
        correct += most_common
    return correct / total

def eval_kmeans(records, raw_np, proj_np, out_dir):
    
    # Get true labels from IPA groups
    ipas = [r["ipa"] for r in records]
    unique_ipas = sorted(set(ipas))
    true_labels = [unique_ipas.index(ipa) for ipa in ipas]
    
    # Determine number of clusters (same as number of unique IPA groups, capped)
    k = min(len(unique_ipas), len(records) // 10, 50)  # Reasonable upper bound
    
    results = {}
    for name, embeddings in [("Raw XLSR", raw_np), ("Projected", proj_np)]:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        pred_labels = kmeans.fit_predict(embeddings)
        
        purity = _purity(true_labels, pred_labels)
        ari = adjusted_rand_score(true_labels, pred_labels)
        
        results[name] = {
            "purity": round(purity, 4),
            "ari": round(ari, 4),
            "n_clusters": k
        }
        
        print(f" {name}: Purity={purity:.4f}, ARI={ari:.4f} (k={k})")
    
    
    results_path = os.path.join(out_dir, "kmeans_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f" K-means results saved to {results_path}")
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset.json")
    parser.add_argument("--embeddings", default="data/embeddings.pt")
    parser.add_argument("--checkpoint", default="checkpoints/pos_aware/best_model.pt")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = "cpu" # Optimized for your AMD laptop

    records, embeddings = load_data(args.dataset, args.embeddings)
    model = ProjectionHead().to(device)
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    state_dict = checkpoint['model_state'] if 'model_state' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    
    raw_np, proj_np = get_projected(records, embeddings, model, device)
    
    print("\n--- Running Metrics ---")
    eval_cosine_vs_ipa(records, proj_np, args.outdir)
    eval_tsne(records, raw_np, proj_np, args.outdir)
    eval_kmeans(records, raw_np, proj_np, args.outdir)

if __name__ == "__main__":
    main()