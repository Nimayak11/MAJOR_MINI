import json
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from model import ProjectionHead

def evaluate_retrieval(dataset_path, embeddings_path, checkpoint_path):
    device = "cpu"
    
    with open(dataset_path, encoding="utf-8") as f:
        records = json.load(f)
    embeddings = torch.load(embeddings_path, map_location="cpu")
    
    model = ProjectionHead()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model_state'] if 'model_state' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    hi_embs, hi_ipas = [], []
    ur_embs, ur_ipas = [], []

    with torch.no_grad():
        for r in tqdm(records, desc="Projecting for Retrieval"):
            raw = embeddings[r["embedding_key"]].float().unsqueeze(0)
            proj = F.normalize(model(raw), dim=1).squeeze(0).numpy()
            
            if r["lang"] == "hi":
                hi_embs.append(proj)
                hi_ipas.append(r["ipa"])
            else:
                ur_embs.append(proj)
                ur_ipas.append(r["ipa"])

    hi_embs = np.array(hi_embs)
    ur_embs = np.array(ur_embs)

    sim_matrix = np.dot(hi_embs, ur_embs.T)

    top1, top5, top10 = 0, 0, 0
    total_queries = len(hi_ipas)

    for i in range(total_queries):
        query_ipa = hi_ipas[i]
        sorted_indices = np.argsort(-sim_matrix[i])
        
        retrieved_ipas = [ur_ipas[idx] for idx in sorted_indices[:10]]
        
        if query_ipa == retrieved_ipas[0]:
            top1 += 1
        if query_ipa in retrieved_ipas[:5]:
            top5 += 1
        if query_ipa in retrieved_ipas[:10]:
            top10 += 1

    print(f"\n --- Cross-Lingual Retrieval Results ---")
    print(f"Top-1 Accuracy:  {top1/total_queries:.4f}")
    print(f"Top-5 Accuracy:  {top5/total_queries:.4f}")
    print(f"Top-10 Accuracy: {top10/total_queries:.4f}")
    print(f"Total Queries:   {total_queries}")

if __name__ == "__main__":
    evaluate_retrieval(
        "data/dataset.json", 
        "data/embeddings.pt", 
        "checkpoints/hard_neg/best_model.pt"
    )