"""nnFoundationViT encoder: build, load weights, extract the 24x24x24 token grid."""
import torch
from einops import rearrange
from dynamic_network_architectures.architectures.primus import Primus

CKPT = "/gpfs/helios/home/hellrand/nnfoundation/checkpoints/nnFoundationViT/checkpoint_final.pth"
ENC = ("eva.", "down_projection.")


def load_encoder(device="cuda"):
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["network_weights"]
    model = Primus(  # values from adaptation_plan.json; patch_drop_rate=0 (no token dropping)
        input_channels=1, embed_dim=1056, patch_embed_size=(8, 8, 8), num_classes=1,
        eva_depth=40, eva_numheads=16, input_shape=(192, 192, 192),
        patch_drop_rate=0.0, drop_path_rate=0.0, init_values=0.1, scale_attn_inner=True)
    res = model.load_state_dict({k: v for k, v in sd.items() if k.startswith(ENC)}, strict=False)
    missing = [k for k in res.missing_keys if k.startswith(ENC)]
    print("missing keys:", len(missing), "| unexpected:", len(res.unexpected_keys))
    assert not missing and not res.unexpected_keys, (missing[:5], res.unexpected_keys[:5])
    return model.to(device).eval()


@torch.no_grad()
def tokens(model, vol_zyx):
    """vol_zyx: float32 numpy (192,192,192), z-scored. Returns (24,24,24,1056) in (z,y,x) order."""
    x = torch.from_numpy(vol_zyx)[None, None].cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t = model.down_projection(x)
        _, _, W, H, D = t.shape
        out = model.eva(rearrange(t, "b c w h d -> b (w h d) c"))
        f = out[0] if isinstance(out, tuple) else out
    return rearrange(f.float(), "b (w h d) c -> (b w) h d c", w=W, h=H, d=D)


@torch.no_grad()
def tokens_multi(model, vol_zyx, layers=(19, 29)):
    """Like tokens(), but also returns intermediate blocks (0-indexed): {'final','L20','L30'} -> (24,24,24,C)."""
    store = {}
    hs = [model.eva.blocks[i].register_forward_hook(
              lambda m, a, o, i=i: store.__setitem__(i, o if torch.is_tensor(o) else o[0])) for i in layers]
    x = torch.from_numpy(vol_zyx)[None, None].cuda()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = model.down_projection(x)
            _, _, W, H, D = t.shape
            out = model.eva(rearrange(t, "b c w h d -> b (w h d) c"))
            f = out[0] if isinstance(out, tuple) else out
    finally:
        for h in hs:
            h.remove()
    res = {"final": f}
    res.update({f"L{i + 1}": store[i] for i in layers})
    return {k: v.float().reshape(W, H, D, -1) for k, v in res.items()}
