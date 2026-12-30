import torch

pA = r"./Group114514/models/ppo/best.pth"
pB = r"./experiments/ppo_ckpt2/latest.pth"
pC = r"./Group114514/models/ppo/latest.pth"

A = torch.load(pA, map_location="cpu")
B = torch.load(pB, map_location="cpu")
C = torch.load(pC, map_location="cpu")

Cmodel = {k: v for k, v in C.items() if k in A}  # drop the 6 extra keys


def maxdiff(x, y):
    ks = set(x) & set(y)
    if not ks:
        return "no common keys"
    mx = 0.0
    for k in ks:
        if tuple(x[k].shape) != tuple(y[k].shape):
            return f"SHAPE MISMATCH at {k}: {tuple(x[k].shape)} vs {tuple(y[k].shape)}"
        mx = max(mx, (x[k].float() - y[k].float()).abs().max().item())
    return round(mx, 6)


print("A(best.pth) keys:", len(A), "B(ckpt2/latest) keys:", len(B),
      "C(latest.pth) model keys:", len(Cmodel))
print("A vs B maxdiff :", maxdiff(A, B))
print("A vs C maxdiff :", maxdiff(A, Cmodel))
print("B vs C maxdiff :", maxdiff(B, Cmodel))
print("C extra keys   :", [k for k in C if k not in A])
