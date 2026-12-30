"""Actor-critic CNN for Hex (AlphaZero-style dual head, sized for CPU speed).

Input : (B, 4, N, N)  -> [own stones, opponent stones, empty cells,
                          1.0 if side-to-move is RED else 0.0]
Output: policy logits (B, N*N)   -- masked with the legal-move mask by caller
        value          (B, 1)    -- tanh, +1 = side to move is winning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class HexNet(nn.Module):
    def __init__(self, size: int = 11, channels: int = 64, blocks: int = 4):
        super().__init__()
        self.size = size
        self.nsq = size * size
        c = channels

        self.stem = nn.Sequential(
            nn.Conv2d(4, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(*[ConvBlock(c) for _ in range(blocks)])

        # ---- policy head ----
        self.p_conv = nn.Conv2d(c, 2, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(2)
        self.p_fc = nn.Linear(2 * self.nsq, self.nsq)

        # ---- value head ----
        self.v_conv = nn.Conv2d(c, 1, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(self.nsq, c)
        self.v_fc2 = nn.Linear(c, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.dim() == 3:                      # (4, N, N) single position
            x = x.unsqueeze(0)
        h = self.stem(x)
        h = self.body(h)

        p = F.relu(self.p_bn(self.p_conv(h)))
        p = p.flatten(1)
        logits = self.p_fc(p)

        v = F.relu(self.v_bn(self.v_conv(h)))
        v = v.flatten(1)
        v = F.relu(self.v_fc1(v))
        value = torch.tanh(self.v_fc2(v))
        return logits, value

    # ------------------------------------------------------------------ #
    def log_probs(self, x, mask=None):
        """log-softmax over legal moves (illegal -> -inf)."""
        logits, value = self.forward(x)
        if mask is not None:
            very_neg = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(~mask, very_neg)
        return F.log_softmax(logits, dim=-1), value

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def pick_device():
    """DirectML -> CUDA -> CPU (same priority the course project uses)."""
    try:  # pragma: no cover
        import torch_directml
        return torch_directml.device()
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


if __name__ == "__main__":
    import time
    torch.set_num_threads(1)
    for cfg in [(64, 4), (48, 4), (48, 3), (32, 3)]:
        net = HexNet(11, cfg[0], cfg[1])
        net.eval()
        x = torch.randn(1, 4, 11, 11)
        with torch.no_grad():
            for _ in range(20):
                net(x)
            t0 = time.perf_counter()
            n = 300
            for _ in range(n):
                net(x)
            dt = (time.perf_counter() - t0) / n * 1e3
        print(f"channels={cfg[0]:3d} blocks={cfg[1]}  params={net.count_parameters():>7,} "
              f"  {dt:.3f} ms/forward (batch=1)")
