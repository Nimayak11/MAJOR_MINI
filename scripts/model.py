"""
model.py

Projection head (MLP) and symmetric InfoNCE contrastive loss.

Imported by train.py and evaluate.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F



class ProjectionHead(nn.Module):
    """
    Maps wav2vec2 embeddings (1024-d) → compact projection space (256-d).

    Architecture:
        Linear(1024 → 512) → LayerNorm → ReLU → Dropout → Linear(512 → 256)

    LayerNorm stabilises training; Dropout prevents the head from memorising
    the small dataset.
    """

    def __init__(
        self,
        input_dim:  int   = 1024,
        hidden_dim: int   = 512,
        proj_dim:   int   = 256,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, input_dim)  →  (B, proj_dim)"""
        return self.net(x)



def contrastive_loss(
    anchor:      torch.Tensor,
    positive:    torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    Symmetric InfoNCE loss.

    anchor   : (B, D)  — projection of anchor items
    positive : (B, D)  — projection of paired positives
                         anchor[i] ↔ positive[i] is the positive pair.
    temperature : scalar (typically 0.05 – 0.20)

    All other (i, j≠i) combinations act as negatives.
    Returns a scalar loss.
    """
    B = anchor.size(0)
    if B < 2:
        return torch.tensor(0.0, requires_grad=True, device=anchor.device)

    z_a = F.normalize(anchor,   dim=1)           
    z_p = F.normalize(positive, dim=1)           

    z_all  = torch.cat([z_a, z_p], dim=0)                        
    logits = torch.matmul(z_all, z_all.T) / temperature            

    eye  = torch.eye(2 * B, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(eye, float("-inf"))

    labels = torch.cat([
        torch.arange(B, 2 * B),
        torch.arange(0, B),
    ]).to(logits.device)

    return F.cross_entropy(logits, labels)



if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head   = ProjectionHead().to(device)
    B      = 8
    x      = torch.randn(B, 1024).to(device)
    z      = head(x)
    loss   = contrastive_loss(z, z.roll(1, 0))

    print(f"Input shape  : {x.shape}")
    print(f"Output shape : {z.shape}")
    print(f"Loss (sanity): {loss.item():.4f}")
    print("  model.py OK")
