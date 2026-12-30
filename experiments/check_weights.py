import torch, os

paths = [
    r"./Group114514/models/ppo/best.pth",
    r"./Group114514/models/ppo/latest.pth",
    r"./experiments/ppo_ckpt2/best.pth",
    r"./experiments/ppo_ckpt2/latest.pth",
]
for p in paths:
    print("==", os.path.basename(p), "exists=", os.path.exists(p),
          "size=", os.path.getsize(p) if os.path.exists(p) else "-")
    if not os.path.exists(p):
        continue
    try:
        obj = torch.load(p, map_location="cpu")
    except Exception as e:
        print("   LOAD ERR:", repr(e))
        continue
    if isinstance(obj, dict):
        keys = list(obj.keys())
        print("   dict  nkeys=", len(keys), " sample=", keys[:6])
        # detect if it's a raw state_dict (keys like stem.0.weight) or a
        # wrapped checkpoint (keys like 'model','optimizer','step')
        sample_k = keys[0] if keys else ""
        print("   first_key=", repr(sample_k))
    else:
        print("   type=", type(obj))
