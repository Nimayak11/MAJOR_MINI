"""
train.py

Loads pre-computed embeddings + IPA labels, builds positive pairs,
and trains the ProjectionHead with InfoNCE contrastive loss.

Usage:
    python scripts/train.py \
        --dataset      data/dataset.json \
        --embeddings   data/embeddings.pt \
        --epochs       100 \
        --batch-size   32 \
        --lr           1e-3 \
        --temperature  0.2 \
        --sim-threshold 0.45 \
        --outdir checkpoints/pos_aware

Requirements:
    pip install torch tqdm
"""

import argparse
import json
import os
import random
from collections import defaultdict
import editdistance
import torch.nn.functional as F

import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from model import ProjectionHead, contrastive_loss



_VOWELS     = set("aeiouæɛɪɔʊəɑɒʌɜiːuːeːoː")
_NASALS     = set("mnŋɲ")
_STOPS      = set("pbtdkgqʔ")
_FRICATIVES = set("fvszʃʒxɣhɦ")


def _phoneme_class(ch: str) -> str:
    if ch in _VOWELS:     return "vowel"
    if ch in _NASALS:     return "nasal"
    if ch in _STOPS:      return "stop"
    if ch in _FRICATIVES: return "fricative"
    return "other"


def ipa_similarity(ipa1, ipa2):
    if not ipa1 or not ipa2:
        return 0.0

    s1, s2 = set(ipa1), set(ipa2)
    jaccard = len(s1 & s2) / len(s1 | s2)

    \
    matches = sum(1 for a, b in zip(ipa1, ipa2) if a == b)
    positional = matches / max(len(ipa1), len(ipa2))

    \
\
    return 0.8 * jaccard + 0.2 * positional

\
\
\

\
\
\
\
\
\
\
\
\
\
\

\
\
\
\
\
\

\
\

\
\
\

\
\


class PairDataset(Dataset):
    """
    Pre-builds (anchor_embedding, positive_embedding) pairs offline.
    Positives are selected by IPA similarity ≥ sim_threshold.

    For small datasets (~200 segments) this is fast and simple.
    """

    def __init__(
        self,
        records:              list,
        embeddings:           dict,
        sim_threshold:        float = 0.3,
        max_positives_each:   int   = 3,
        seed:                 int   = 42,
    ):
        random.seed(seed)

        valid = [
            r for r in records
            if r.get("ipa") and r.get("embedding_key")
            and r["embedding_key"] in embeddings
        ]
        print(f"   Valid records (IPA + embedding): {len(valid)}")

        self.pairs = self._build(valid, embeddings, sim_threshold, max_positives_each)
        print(f"   Pairs built: {len(self.pairs)}")

\
\
\
\
\
\
\

\
\
\
\
\
\

\
\
\

\

    @staticmethod
    def _build(valid, embeddings, threshold, max_per_anchor):
        pairs = []

        for i, anchor in enumerate(valid):
            a_emb = embeddings[anchor["embedding_key"]]
            a_ipa = anchor["ipa"]

            pos_candidates = []
            neg_candidates = []

            for j, other in enumerate(valid):
                if i == j:
                    continue

                sim = ipa_similarity(a_ipa, other["ipa"])

                if sim >= threshold:
                    pos_candidates.append((sim, other))
                else:
                    neg_candidates.append((sim, other))

            pos_candidates.sort(key=lambda t: -t[0])

            \
            neg_candidates.sort(key=lambda t: -t[0])

            selected_pos = pos_candidates[:max_per_anchor]
            selected_neg = neg_candidates[:max_per_anchor]

            for (_, p_item), (_, n_item) in zip(selected_pos, selected_neg):
                p_emb = embeddings[p_item["embedding_key"]]
                n_emb = embeddings[n_item["embedding_key"]]

                \
                pairs.append((a_emb, p_emb))

        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        a, p = self.pairs[idx]
        return a.float(), p.float()



def train(
    dataset_path:    str,
    embeddings_path: str,
    out_dir:         str,
    epochs:          int,
    batch_size:      int,
    lr:              float,
    temperature:     float,
    sim_threshold:   float,
) -> None:

    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}\n")

    with open(dataset_path, encoding="utf-8") as f:
        records = json.load(f)

    embeddings = torch.load(embeddings_path, map_location="cpu")
    print(f"  Records: {len(records)}  |  Embeddings: {len(embeddings)}\n")

    ds = PairDataset(records, embeddings, sim_threshold=sim_threshold)
    if len(ds) == 0:
        raise RuntimeError(
            "No training pairs were created.\n"
            "Check your IPA lookup table, or lower --sim-threshold."
        )

    loader = DataLoader(
        ds,
        batch_size = batch_size,
        shuffle    = True,
        drop_last  = True,                                                   
    )

    model     = ProjectionHead().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss    = float("inf")
    loss_history = []

    print(f"\n  Training for {epochs} epochs …")
    print(f"   batch_size={batch_size}  lr={lr}  τ={temperature}  "
          f"sim_threshold={sim_threshold}\n")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for anchor_emb, pos_emb in loader:
            anchor_emb = anchor_emb.to(device)
            pos_emb    = pos_emb.to(device)

            z_a = model(anchor_emb)
            z_p = model(pos_emb)

            loss = contrastive_loss(z_a, z_p, temperature=temperature)

\
\

\
\
\
\

            
\
\

\

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()
        avg = epoch_loss / max(len(loader), 1)
        loss_history.append(avg)

        print(f"Epoch {epoch:3d}/{epochs}  |  loss = {avg:.4f}  |  "
              f"lr = {scheduler.get_last_lr()[0]:.2e}")

        if avg < best_loss:
            best_loss = avg
            ckpt = {
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "loss":        best_loss,
                "config": {
                    "input_dim":   1024,
                    "hidden_dim":  512,
                    "proj_dim":    256,
                    "temperature": temperature,
                },
            }
            torch.save(ckpt, os.path.join(out_dir, "best_model.pt"))

    torch.save(model.state_dict(), os.path.join(out_dir, "final_model.pt"))

    history_path = os.path.join(out_dir, "loss_history.json")
    with open(history_path, "w") as f:
        json.dump(loss_history, f)

    print(f"\n  Best model  →  {out_dir}/best_model.pt  (loss={best_loss:.4f})")
    print(f"  Final model →  {out_dir}/final_model.pt")
    print(f"  Loss curve  →  {history_path}\n")



if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train projection head with InfoNCE loss.")
    p.add_argument("--dataset",       default="data/dataset.json")
    p.add_argument("--embeddings",    default="data/embeddings.pt")
    p.add_argument("--outdir",        default="checkpoints")
    p.add_argument("--epochs",        type=int,   default=30)
    p.add_argument("--batch-size",    type=int,   default=16)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--temperature",   type=float, default=0.07)
    p.add_argument("--sim-threshold", type=float, default=0.6,
                   help="Min IPA similarity to form a positive pair (default: 0.6)")
    args = p.parse_args()

    train(
        dataset_path    = args.dataset,
        embeddings_path = args.embeddings,
        out_dir         = args.outdir,
        epochs          = args.epochs,
        batch_size      = args.batch_size,
        lr              = args.lr,
        temperature     = args.temperature,
        sim_threshold   = args.sim_threshold,
    )
