"""
evaluate.py

Three evaluations:
  1. Cosine similarity vs IPA similarity  → Pearson correlation + scatter plot
  2. t-SNE visualisation of raw vs projected embeddings
  3. k-Means clustering purity + ARI against IPA groups

Usage:
    python evaluate.py \
        --dataset     data/dataset.json \
        --embeddings  data/embeddings.pt \
        --checkpoint  checkpoints/design_changes/best_model.pt \
        --outdir      results5

Requirements:
    pip install torch scikit-learn matplotlib tqdm
"""

import argparse
import json
import os
from collections import Counter

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tqdm import tqdm
import matplotlib 

from model import ProjectionHead
from train import ipa_similarity                              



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
    """Return (raw_np, proj_np) as numpy arrays, shape (N, dim)."""
    raw_list  = []
    proj_list = []
    model.eval()

    with torch.no_grad():
        for r in tqdm(records, desc="Projecting"):
            raw  = embeddings[r["embedding_key"]].float().unsqueeze(0).to(device)
            proj = F.normalize(model(raw), dim=1)
            raw_list.append(raw.squeeze().cpu().numpy())
            proj_list.append(proj.squeeze().cpu().numpy())

    return np.array(raw_list), np.array(proj_list)



def eval_cosine_vs_ipa(records: list, proj_np: np.ndarray, out_dir: str) -> float:
    """
    Computes cosine similarity for every pair (i, j) and compares it to the
    IPA similarity heuristic. Saves a scatter plot and returns Pearson r.
    """
    N        = len(records)
    cos_vals = []
    ipa_vals = []

    for i in range(N):
        for j in range(i + 1, N):
            e1  = proj_np[i]
            e2  = proj_np[j]
            cos = float(np.dot(e1, e2) /
                        (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-9))
            ipa = ipa_similarity(records[i]["ipa"], records[j]["ipa"])
            cos_vals.append(cos)
            ipa_vals.append(ipa)

    cos_arr = np.array(cos_vals)
    ipa_arr = np.array(ipa_vals)
    r       = float(np.corrcoef(cos_arr, ipa_arr)[0, 1])

    print(f"   Pearson r (cosine vs IPA sim): {r:.4f}")
    print(f"   (higher = projected space better captures phonological similarity)")

    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(ipa_arr, cos_arr, alpha=0.25, s=8,
                    c=cos_arr, cmap="plasma", vmin=-1, vmax=1)
    fig.colorbar(sc, ax=ax, label="Cosine Similarity")
    ax.set_xlabel("IPA Similarity (heuristic)")
    ax.set_ylabel("Cosine Similarity (projected space)")
    ax.set_title(f"Cosine vs IPA Similarity  |  Pearson r = {r:.3f}")
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    plt.tight_layout()
    path = os.path.join(out_dir, "cosine_vs_ipa.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"   Plot → {path}")
    return r



def _tsne(emb: np.ndarray, perplexity: int = 15, seed: int = 42) -> np.ndarray:
    perp = min(perplexity, len(emb) - 1)
    return TSNE(n_components=2, perplexity=perp,
                random_state=seed, max_iter=1000).fit_transform(emb)


def eval_tsne(
    records:    list,
    raw_np:     np.ndarray,
    proj_np:    np.ndarray,
    out_dir:    str,
) -> None:
    ipas        = [r["ipa"]  for r in records]
    langs       = [r["lang"] for r in records]
    unique_ipas = sorted(set(ipas))
    ipa_idx     = [unique_ipas.index(ip) for ip in ipas]
    cmap = matplotlib.colormaps.get_cmap("tab20").resampled(max(len(unique_ipas), 1))

    lang_markers = {"hi": "o", "ur": "^"}

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, emb, title in zip(
        axes,
        [raw_np, proj_np],
        ["Raw XLSR Embeddings", "Projected Embeddings"],
    ):
        reduced = _tsne(emb)

        for lang, marker in lang_markers.items():
            mask = [i for i, r in enumerate(records) if r["lang"] == lang]
            if not mask:
                continue
            ax.scatter(
                reduced[mask, 0], reduced[mask, 1],
                c=[cmap(ipa_idx[i]) for i in mask],
                marker=marker, s=55, alpha=0.85,
                edgecolors="white", linewidths=0.3,
                label=f"{'Hindi' if lang == 'hi' else 'Urdu'} ({marker})",
            )

        for i, (x, y) in enumerate(reduced[:25]):
            ax.annotate(ipas[i], (x, y), fontsize=6, alpha=0.75,
                        xytext=(2, 2), textcoords="offset points")

        ax.set_title(f"t-SNE: {title}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.axis("off")

    plt.suptitle(
        "Colour = IPA group  |   Hindi   Urdu",
        fontsize=11, y=1.01
    )
    plt.tight_layout()
    path = os.path.join(out_dir, "tsne.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   t-SNE plot → {path}")



def _purity(true: list, pred: np.ndarray) -> float:
    total, correct = len(true), 0
    for c in set(pred):
        idxs   = [i for i, p in enumerate(pred) if p == c]
        counts = Counter(true[i] for i in idxs)
        correct += counts.most_common(1)[0][1]
    return correct / total


def eval_kmeans(
    records:  list,
    raw_np:   np.ndarray,
    proj_np:  np.ndarray,
    out_dir:  str,
) -> dict:
    ipas        = [r["ipa"] for r in records]
    unique_ipas = sorted(set(ipas))
    true_labels = [unique_ipas.index(ip) for ip in ipas]
    k           = max(2, min(len(unique_ipas), len(records) // 3))

    results = {}
    for label, emb in [("raw XLSR", raw_np), ("projected", proj_np)]:
        km   = KMeans(n_clusters=k, random_state=42, n_init=10)
        pred = km.fit_predict(emb)
        pur  = _purity(true_labels, pred)
        ari  = adjusted_rand_score(true_labels, pred)
        results[label] = {"purity": round(pur, 4), "ARI": round(ari, 4)}
        print(f"   {label:>12s}  |  purity={pur:.3f}  ARI={ari:.3f}")

    path = os.path.join(out_dir, "kmeans_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"   Results → {path}")
    return results



def evaluate(
    dataset_path:    str,
    embeddings_path: str,
    checkpoint_path: str,
    out_dir:         str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records, embeddings = load_data(dataset_path, embeddings_path)
    print(f"  Evaluation records: {len(records)}\n")

    model = ProjectionHead().to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    print(f"  Model loaded from {checkpoint_path}\n")

    raw_np, proj_np = get_projected(records, embeddings, model, device)

    print("\n 1. Cosine vs IPA Similarity ")
    eval_cosine_vs_ipa(records, proj_np, out_dir)

    print("\n 2. t-SNE Visualisation ")
    eval_tsne(records, raw_np, proj_np, out_dir)

    print("\n 3. k-Means Clustering ")
    eval_kmeans(records, raw_np, proj_np, out_dir)

    print(f"\n  All results saved in: {out_dir}/\n")



if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",     default="data/dataset.json")
    p.add_argument("--embeddings",  default="data/embeddings.pt")
    p.add_argument("--checkpoint",  default="checkpoints/best_model.pt")
    p.add_argument("--outdir",      default="results")
    args = p.parse_args()

    evaluate(
        dataset_path    = args.dataset,
        embeddings_path = args.embeddings,
        checkpoint_path = args.checkpoint,
        out_dir         = args.outdir,
    )
