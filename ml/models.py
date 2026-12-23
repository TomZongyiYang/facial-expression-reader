"""Small heads on top of frozen per-frame features."""
import torch
import torch.nn as nn

N_CLASSES = 6


class CausalHead(nn.Module):
    """Per-frame features -> expression logits, looking only at past frames.

    With kernel=3 and dilations 1,2,4,8 the output at time t depends on frames
    t-30..t (about 2 s at 15 fps), so memory is bounded and a long webcam session
    cannot drift. With kernel=1 the same network sees a single frame, which gives
    a like-for-like "no temporal context" baseline.
    """

    def __init__(self, feat_dim, blend_dim=52, width=96, kernel=3, dilations=(1, 2, 4, 8), dropout=0.4):
        super().__init__()
        self.feat_dim, self.blend_dim = feat_dim, blend_dim
        dim = feat_dim + blend_dim
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        parts = []
        if feat_dim:
            self.proj_f = nn.Linear(feat_dim, 64)
            parts.append(64)
        if blend_dim:
            self.proj_b = nn.Linear(blend_dim, 32)
            parts.append(32)
        self.inp = nn.Linear(sum(parts), width)
        self.drop_in = nn.Dropout(dropout)
        self.convs = nn.ModuleList(nn.Conv1d(width, width, kernel, dilation=d) for d in dilations)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in dilations)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, N_CLASSES)
        self.receptive_field = 1 + sum((kernel - 1) * d for d in dilations)

    def forward(self, x, ref):
        """x: (B, T + receptive_field - 1, D) and ref: (B, D) -> (B, T, 6).

        `ref` is the same features measured on a neutral face: the person's own when
        available, otherwise the average neutral face of the training actors.
        """
        x = (x - ref[:, None] - self.mean) / self.std
        parts = []
        if self.feat_dim:
            parts.append(self.proj_f(self.drop_in(x[..., : self.feat_dim])))
        if self.blend_dim:
            parts.append(self.proj_b(x[..., self.feat_dim :]))
        h = self.inp(torch.relu(torch.cat(parts, -1)))
        for conv, norm in zip(self.convs, self.norms):
            y = conv(torch.relu(norm(h)).transpose(1, 2)).transpose(1, 2)
            h = h[:, h.shape[1] - y.shape[1] :] + self.drop(y)
        return self.out(torch.relu(h))


def pad_left(x, n):
    """Repeat the first frame n times: what the browser does while its buffer fills."""
    return torch.cat([x[:, :1].expand(-1, n, -1), x], 1) if n else x
