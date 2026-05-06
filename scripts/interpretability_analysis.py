import json
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import umap
from scipy.spatial.distance import cdist
from collections import defaultdict
from tqdm import tqdm
from model import ProjectionHead

# PHONOLOGICAL FAMILIES & FEATURES

PHONEME_FAMILIES = {
    "Stops": ["p", "b", "t", "d", "k", "g", "ʈ", "ɖ", "pʰ", "b̤", "tʰ", "d̤", "kʰ", "ɡ̤", "ʈʰ", "ɖ̤"],
    "Nasals": ["m", "n", "ɳ", "ŋ", "ɲ"],
    "Fricatives": ["s", "ʃ", "z", "f", "v", "h", "ɦ", "x", "ɣ"],
    "Affricates": ["t͡ʃ", "d͡ʒ", "t͡ʃʰ", "d͡ʒ̤"],
    "Vowels": ["a", "i", "u", "e", "o", "æ", "ɛ", "ɪ", "ɔ", "ʊ", "ə", "aː", "iː", "uː", "eː", "oː"]
}

ARTICULATORY_FEATURES = {
    "Voiced": ["b", "d", "g", "ɖ", "m", "n", "v", "z", "ɦ", "d͡ʒ", "a", "i", "u", "e", "o"],
    "Aspirated": ["pʰ", "b̤", "tʰ", "d̤", "kʰ", "ɡ̤", "ʈʰ", "ɖ̤", "t͡ʃʰ", "d͡ʒ̤"],
    "Retroflex": ["ʈ", "ɖ", "ɳ", "ʈʰ", "ɖ̤"]
}

def load_and_project(dataset_path, embeddings_path, checkpoint_path):
    device = "cpu"
    with open(dataset_path, encoding="utf-8") as f:
        records = json.load(f)
    embeddings = torch.load(embeddings_path, map_location="cpu")
    
    model = ProjectionHead()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'] if 'model_state' in ckpt else ckpt)
    model.eval()

    data = []
    with torch.no_grad():
        for r in tqdm(records, desc="Extracting Manifold"):
            raw_vec = embeddings[r["embedding_key"]].float().unsqueeze(0)
            proj_vec = F.normalize(model(raw_vec), dim=1).squeeze(0).numpy()
            
            # Map IPA to Family
            first_phone = r["ipa"].split()[0] if r["ipa"] else "UNK"
            family = "Other"
            for fam, phones in PHONEME_FAMILIES.items():
                if first_phone in phones:
                    family = fam
                    break
            
            data.append({
                "word": r["text"],
                "lang": r["lang"],
                "ipa": r["ipa"],
                "first_phone": first_phone,
                "family": family,
                "raw": raw_vec.squeeze(0).numpy(),
                "projected": proj_vec
            })
    return pd.DataFrame(data)


def analyze_family_cohesion(df, outdir):
    print("--- 1. Analyzing Family Cohesion ---")
    families = df[df['family'] != 'Other']['family'].unique()
    cohesion_results = []

    for fam in families:
        fam_embs = np.stack(df[df['family'] == fam]['projected'].values)
        other_embs = np.stack(df[df['family'] != fam]['projected'].values)
        
        # Intra-family distance
        intra_dist = np.mean(cdist(fam_embs, fam_embs, metric='cosine'))
        # Inter-family distance
        inter_dist = np.mean(cdist(fam_embs, other_embs, metric='cosine'))
        
        cohesion_results.append({"Family": fam, "Intra-Dist": intra_dist, "Inter-Dist": inter_dist})
    
    res_df = pd.DataFrame(cohesion_results)
    res_df.to_csv(f"{outdir}/family_cohesion.csv", index=False)
    print(res_df)


def plot_manifold(df, outdir):
    print("--- 2 & 4. Visualizing Manifold (UMAP) ---")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    
    for space in ["raw", "projected"]:
        embs = np.stack(df[space].values)
        u_emb = reducer.fit_transform(embs)
        
        plt.figure(figsize=(12, 8))
        sns.scatterplot(x=u_emb[:,0], y=u_emb[:,1], hue=df['family'], style=df['lang'], 
                        palette="viridis", alpha=0.6, s=40)
        plt.title(f"UMAP Manifold: {space.capitalize()} XLSR Space")
        plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
        plt.savefig(f"{outdir}/umap_{space}.png", dpi=300, bbox_inches='tight')
        plt.close()


def analyze_features(df, outdir):
    print("--- 3. Analyzing Articulatory Features ---")
    results = []
    for feat_name, target_phones in ARTICULATORY_FEATURES.items():
        feat_mask = df['first_phone'].isin(target_phones)
        if feat_mask.sum() < 2: continue
        
        feat_embs = np.stack(df[feat_mask]['projected'].values)
        non_feat_embs = np.stack(df[~feat_mask]['projected'].values)
        
        intra = np.mean(cdist(feat_embs, feat_embs, metric='cosine'))
        inter = np.mean(cdist(feat_embs, non_feat_embs, metric='cosine'))
        results.append({"Feature": feat_name, "Preservation_Ratio": inter/intra})
    
    feat_df = pd.DataFrame(results)
    feat_df.to_csv(f"{outdir}/feature_preservation.csv", index=False)
    print(feat_df)


def failure_analysis(df, outdir):
    print("--- 5. Failure Analysis ---")
    top_phones = df['first_phone'].value_counts().nlargest(15).index
    subset = df[df['first_phone'].isin(top_phones)]
    
    embs = np.stack(subset['projected'].values)
    labels = subset['first_phone'].values
    
    # Compute centroid distances
    centroids = {p: embs[labels == p].mean(axis=0) for p in top_phones}
    cent_matrix = np.zeros((len(top_phones), len(top_phones)))
    
    for i, p1 in enumerate(top_phones):
        for j, p2 in enumerate(top_phones):
            cent_matrix[i, j] = 1 - np.dot(centroids[p1], centroids[p2]) # Cosine dist

    plt.figure(figsize=(10, 8))
    sns.heatmap(cent_matrix, xticklabels=top_phones, yticklabels=top_phones, cmap="YlGnBu")
    plt.title("Phoneme Centroid Distances (Lower = More Confused)")
    plt.savefig(f"{outdir}/failure_heatmap.png")
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset.json")
    parser.add_argument("--embeddings", default="data/embeddings.pt")
    parser.add_argument("--checkpoint", default="checkpoints/hard_neg_mining/best_model.pt")
    parser.add_argument("--outdir", default="results_research")
    args = parser.parse_args()
    
    os.makedirs(args.outdir, exist_ok=True)
    df = load_and_project(args.dataset, args.embeddings, args.checkpoint)
    
    analyze_family_cohesion(df, args.outdir)
    plot_manifold(df, args.outdir)
    analyze_features(df, args.outdir)
    failure_analysis(df, args.outdir)
    print(f"\n✅ Research Analysis Complete. Results in {args.outdir}/")

if __name__ == "__main__":
    main()