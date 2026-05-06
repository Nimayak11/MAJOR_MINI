import argparse
import json
import os
import random
import unicodedata
from collections import defaultdict
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import ProjectionHead, contrastive_loss

torch.set_num_threads(os.cpu_count() or 8)

def ipa_similarity(ipa1, ipa2):
    if not ipa1 or not ipa2:
        return 0.0
    s1, s2 = set(ipa1), set(ipa2)
    jaccard = len(s1 & s2) / len(s1 | s2) if len(s1 | s2) > 0 else 0
    matches = sum(1 for a, b in zip(ipa1, ipa2) if a == b)
    positional = matches / max(len(ipa1), len(ipa2))
    return 0.35 * jaccard + 0.65 * positional

class PairDataset(Dataset):
    
    def __init__(self, records, embeddings, sim_threshold=0.75, max_per_anchor=2, seed=42):
        random.seed(seed)
        valid = [r for r in records if r.get("ipa") and r.get("embedding_key") in embeddings]
        print(f"   Valid records: {len(valid)}")

        self.ipa_to_records = defaultdict(list)
        for r in valid:
            norm_ipa = unicodedata.normalize('NFC', r["ipa"])
            self.ipa_to_records[norm_ipa].append(r)
            
        self.triplets = self._build_hard_triplets(valid, embeddings, sim_threshold, max_per_anchor)
        print(f"   Triplets built: {len(self.triplets)}")

    def _build_hard_triplets(self, valid, embeddings, threshold, max_per):
        triplets = []
        unique_ipas = list(self.ipa_to_records.keys())

        for anchor in tqdm(valid, desc="Mining Hard Negatives"):
            a_emb = embeddings[anchor["embedding_key"]]
            a_ipa = unicodedata.normalize('NFC', anchor["ipa"])

            
            positives = [r for r in self.ipa_to_records[a_ipa] if r != anchor]
            if not positives: continue 

            
            hard_negatives = []
            search_pool = random.sample(unique_ipas, min(200, len(unique_ipas)))
            
            for other_ipa in search_pool:
                if other_ipa == a_ipa: continue
                sim = ipa_similarity(a_ipa, other_ipa)
                
                if 0.4 <= sim <= 0.7:
                    hard_negatives.extend(self.ipa_to_records[other_ipa])
                if len(hard_negatives) > 10: break

           
            random.shuffle(positives)
            random.shuffle(hard_negatives)
            
            for i in range(min(len(positives), max_per)):
                p_emb = embeddings[positives[i]["embedding_key"]]
                # Use a hard negative if found, otherwise a random negative worked well
                if hard_negatives:
                    n_emb = embeddings[hard_negatives[i % len(hard_negatives)]["embedding_key"]]
                else:
                    random_r = random.choice(valid)
                    n_emb = embeddings[random_r["embedding_key"]]
                
                triplets.append((a_emb, p_emb, n_emb))

        return triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        a, p, n = self.triplets[idx]
        return a.float(), p.float(), n.float()

def train(dataset_path, embeddings_path, out_dir, epochs, batch_size, lr, temperature, sim_threshold):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cpu")
    
    with open(dataset_path, encoding="utf-8") as f:
        records = json.load(f)
    embeddings = torch.load(embeddings_path, map_location="cpu")

    ds = PairDataset(records, embeddings, sim_threshold=sim_threshold)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model = ProjectionHead().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n Training with Hard Negative Mining (τ={temperature})")
    
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}")

        for anchor_emb, pos_emb, neg_emb in pbar:
            anchor_emb, pos_emb, neg_emb = anchor_emb.to(device), pos_emb.to(device), neg_emb.to(device)

           
            z_a = model(anchor_emb)
            z_p = model(pos_emb)
            z_n = model(neg_emb)
            
            
            loss = contrastive_loss(z_a, z_p, temperature=temperature)
            
            # Additional Triplet constraint: (for Hard Negs)
            # dist_pos = 1 - F.cosine_similarity(z_a, z_p)
            # dist_neg = 1 - F.cosine_similarity(z_a, z_n)
            # triplet_loss = F.relu(dist_pos - dist_neg + 0.1).mean()
            # total_loss = loss + triplet_loss

            # Additional Triplet constraint: (for Hard Negs, didnt yield significant gains in preliminary tests, so commented out for now)
            # dist_pos = 1 - F.cosine_similarity(z_a, z_p)
            # dist_neg = 1 - F.cosine_similarity(z_a, z_n)
            # triplet_loss = F.relu(dist_pos - dist_neg + 0.1).mean()
            # total_loss = loss + triplet_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg = epoch_loss / len(loader)
        if avg < best_loss:
            best_loss = avg
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
        
    print(f"\n Final model saved to {out_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",       default="data/dataset.json")
    p.add_argument("--embeddings",    default="data/embeddings.pt")
    p.add_argument("--outdir",        default="checkpoints/hard_neg_mining")
    p.add_argument("--epochs",        type=int,   default=100)
    p.add_argument("--batch-size",    type=int,   default=64)
    p.add_argument("--lr",            type=float, default=5e-4)
    p.add_argument("--temperature",   type=float, default=0.07)
    p.add_argument("--sim-threshold", type=float, default=0.75)
    args = p.parse_args()

    train(args.dataset, args.embeddings, args.outdir, args.epochs, 
          args.batch_size, args.lr, args.temperature, args.sim_threshold)