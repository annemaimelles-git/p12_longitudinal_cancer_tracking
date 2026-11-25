"""Smoke test: build the nnFoundationViT encoder, load weights, extract tokens.

Input tensor layout is (B, 1, Z, Y, X) (same as numpy arrays from SimpleITK).
Output token grid is (B, 1056, 24, 24, 24) in the same (Z, Y, X) order;
one token covers 8x8x8 voxels (8 mm at 1 mm spacing).
"""
import collections
import torch
from einops import rearrange
from dynamic_network_architectures.architectures.primus import Primus

CKPT = "/gpfs/helios/home/hellrand/nnfoundation/checkpoints/nnFoundationViT/checkpoint_final.pth"
ENC_PREFIXES = ("eva.", "down_projection.")

ck = torch.load(CKPT, map_location="cpu", weights_only=True)
sd = ck["network_weights"]
print("checkpoint keys:", len(sd))
print("first keys:", list(sd)[:5])
print("top-level groups:", collections.Counter(k.split(".")[0] for k in sd))

# Encoder only. Values from adaptation_plan.json (patch_drop_rate=0: no token dropping).
model = Primus(
    input_channels=1, embed_dim=1056, patch_embed_size=(8, 8, 8), num_classes=1,
    eva_depth=40, eva_numheads=16, input_shape=(192, 192, 192),
    patch_drop_rate=0.0, drop_path_rate=0.0, init_values=0.1, scale_attn_inner=True,
)
enc_sd = {k: v for k, v in sd.items() if k.startswith(ENC_PREFIXES)}
res = model.load_state_dict(enc_sd, strict=False)
missing = [k for k in res.missing_keys if k.startswith(ENC_PREFIXES)]
print("encoder keys in checkpoint:", len(enc_sd))
print("encoder keys MISSING (want 0):", len(missing), missing[:5])
print("unexpected (want 0):", len(res.unexpected_keys), res.unexpected_keys[:5])
assert not missing and not res.unexpected_keys, "weights did not load cleanly"

model = model.cuda().eval()
x = torch.randn(1, 1, 192, 192, 192, device="cuda")
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    t = model.down_projection(x)
    B, C, W, H, D = t.shape
    t = rearrange(t, "b c w h d -> b (w h d) c")
    out = model.eva(t)
    feats = out[0] if isinstance(out, tuple) else out
feats = rearrange(feats.float(), "b (w h d) c -> b c w h d", w=W, h=H, d=D)
print("token grid:", tuple(feats.shape), "finite:", bool(torch.isfinite(feats).all()))
print("peak GPU memory (GB):", round(torch.cuda.max_memory_allocated() / 1e9, 1))
