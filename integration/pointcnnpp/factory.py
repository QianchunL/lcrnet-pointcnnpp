"""Shared factory used by all four upstream model entry points."""
def build_encoder(cfg):
    kind = cfg.backbone.get("backbone_type", "kpconv")
    if kind == "kpconv":
        from experiments.lcrnet.backbone4 import KPEncoder
        b = cfg.backbone
        return KPEncoder(b.input_dim, b.init_dim, b.kernel_size,
                         b.init_radius, b.init_sigma, b.group_norm)
    if kind != "pointcnnpp":
        raise ValueError(f"Unknown backbone_type: {kind}")
    if cfg.backbone.input_dim != 1 or cfg.backbone.init_dim != 64:
        raise ValueError("P1 requires input_dim=1 and init_dim=64")
    from .encoder import PointCNNEncoder
    return PointCNNEncoder(**dict(cfg.backbone.get("pointcnnpp", {})))
