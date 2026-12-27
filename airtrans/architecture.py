"""Shared column-masked ViT-MAE for 16-ring scan windows."""

import torch
from torch import nn

INVALID_FILL = -5.0
MASK_RATIO = 0.5
INFER_PASSES = 16


class PatchEmbed(nn.Module):
    def __init__(self, H, W, p, D):
        super().__init__()
        self.p = p
        self.nh, self.nw = H // p, W // p
        self.L = self.nh * self.nw
        self.proj = nn.Linear(p * p, D)

    def to_patches(self, x):
        patches = x.squeeze(1).unfold(1, self.p, self.p).unfold(2, self.p, self.p)
        return patches.contiguous().view(x.shape[0], -1, self.p * self.p)

    def forward(self, x):
        return self.proj(self.to_patches(x))


class MAE(nn.Module):
    """Four encoder layers and a two-layer decoder for the released checkpoints."""

    def __init__(self, H=16, W=64, p=4, D=128, nh=4, dep=4):
        super().__init__()
        self.pe = PatchEmbed(H, W, p, D)
        self.L, self.p = self.pe.L, p
        self.nh, self.nw = self.pe.nh, self.pe.nw
        self.pos = nn.Parameter(torch.randn(1, self.L, D) * 0.02)
        enc = nn.TransformerEncoderLayer(D, nh, D * 4, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, dep, enable_nested_tensor=False)
        dec = nn.TransformerEncoderLayer(D, nh, D * 4, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(dec, 2, enable_nested_tensor=False)
        self.head = nn.Linear(D, p * p)
        self.mask_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)

    def _block_mask_idx(self, batch, ratio, device):
        """Mask whole patch columns across every ring, independently per window."""
        nmask = max(1, int(round(self.nw * ratio)))
        patch_cols = torch.arange(self.L, device=device) % self.nw
        masked, visible = [], []
        for _ in range(batch):
            cols = torch.randperm(self.nw, device=device)[:nmask]
            selection = torch.zeros(self.nw, dtype=torch.bool, device=device)
            selection[cols] = True
            is_masked = selection[patch_cols]
            masked.append(torch.where(is_masked)[0])
            visible.append(torch.where(~is_masked)[0])
        return torch.stack(masked), torch.stack(visible)

    def forward(self, x, r=MASK_RATIO):
        batch = x.shape[0]
        tokens = self.pe(x) + self.pos
        masked, visible = self._block_mask_idx(batch, r, x.device)
        rows = torch.arange(batch, device=x.device).unsqueeze(1)
        encoded = self.encoder(tokens[rows, visible])
        restored = (self.mask_token + self.pos).expand(batch, -1, -1).clone()
        restored[rows, visible] = encoded
        return self.head(self.decoder(restored)), masked

    @torch.no_grad()
    def masked_anomaly(self, x, r=MASK_RATIO, passes=INFER_PASSES):
        """Average squared error at each patch only over passes hiding that patch."""
        target = self.pe.to_patches(x)
        error = torch.zeros_like(target)
        count = torch.zeros(target.shape[:2], device=x.device)
        rows = torch.arange(x.shape[0], device=x.device).unsqueeze(1)
        for _ in range(passes):
            rec, masked = self.forward(x, r)
            error[rows, masked] += (rec[rows, masked] - target[rows, masked]) ** 2
            count[rows, masked] += 1
        return error / count.clamp(min=1).unsqueeze(-1)
