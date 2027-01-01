"""PointCNN++ convolutions on the existing LCR-Net four-level point tables."""
import math
import torch
from torch import nn
from layers.conv import PointConv3d
from layers.triplets import build_triplets_segmented, radius_scaler_for_kernel_size
from layers.contract import TripletContract


class Block(nn.Module):
    """Bottleneck spatial residual; cross-level shortcut uses identical edges."""
    def __init__(self, cin, cout, width):
        super().__init__()
        self.reduce = nn.Linear(cin, width)
        self.norm1 = nn.LayerNorm(width)
        self.conv = PointConv3d(width, width, kernel_size=3, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.expand = nn.Linear(width, cout)
        self.skip = nn.Linear(cin, cout, bias=False) if cin != cout else nn.Identity()
        self.norm3 = nn.LayerNorm(cout)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x, rule, cross):
        i, j, k, offsets, n = rule
        z = self.act(self.norm1(self.reduce(x)))
        z = self.conv(z, i, j, k, n,
                      contract=TripletContract(k_sorted=True), seg_offs=offsets)
        z = self.expand(self.act(self.norm2(z)))
        if cross:
            # Mean aggregation to query rows, using the exact same radius edges.
            pooled = x.new_zeros((n, x.shape[1]))
            pooled.index_add_(0, i.long(), x[j.long()])
            count = torch.bincount(i.long(), minlength=n).clamp_min(1)
            x = pooled / count.to(x.dtype).unsqueeze(1)
        return self.act(self.norm3(z + self.skip(x)))


class PointCNNEncoder(nn.Module):
    def __init__(self, radii=(1.275, 2.55, 5.1, 10.2),
                 cross_radii=(1.275, 2.55, 5.1),
                 widths=(32, 64, 128, 256), blocks=(1, 2, 2, 2),
                 debug=False):
        super().__init__()
        if len(radii) != 4 or len(cross_radii) != 3:
            raise ValueError("Expected four same-level and three cross-level radii")
        if any(not math.isfinite(float(r)) or r <= 0 for r in (*radii, *cross_radii)):
            raise ValueError("Radii must be finite and positive")
        if len(widths) != 4 or len(blocks) != 4 or any(int(v) != v or v < 1 for v in (*widths, *blocks)):
            raise ValueError("widths and blocks must contain four positive integers")
        self.spec = dict(version=1, radii=list(radii), cross_radii=list(cross_radii),
                         widths=list(widths), blocks=list(blocks),
                         normalization="per-point LayerNorm", precision="float32")
        self.debug = debug
        self.stats = []
        channels = (128, 256, 512, 1024)
        self.stages = nn.ModuleList()
        cin = 1
        for c, w, depth in zip(channels, widths, blocks):
            stage = nn.ModuleList([Block(cin, c, w)])
            stage.extend(Block(c, c, w) for _ in range(depth - 1))
            self.stages.append(stage)
            cin = c

    def get_extra_state(self):
        return self.spec

    def set_extra_state(self, state):
        if state != self.spec:
            raise RuntimeError("PointCNN++ checkpoint architecture/geometry mismatch")

    def _rule(self, points, ids, sizes, source, target, radius):
        scale = radius_scaler_for_kernel_size(3)
        i, j, k, offsets, _ = build_triplets_segmented(
            points=points[source], sample_inds=ids[source], sample_sizes=sizes[source],
            query_points=points[target], query_sample_inds=ids[target],
            query_sample_sizes=sizes[target], neighbor_radius=float(radius),
            kernel_size=(3, 3, 3), radius_scaler=scale)
        n = len(points[target])
        counts = torch.bincount(i.long(), minlength=n)
        if counts.numel() != n or (counts == 0).any():
            raise RuntimeError(f"Empty query neighborhood or invalid output index: {source}->{target}")
        if self.debug:
            if i.numel() == 0 or j.min() < 0 or j.max() >= len(points[source]):
                raise RuntimeError("Invalid input indices")
            if k.min() < 0 or k.max() >= 27 or (k[1:] < k[:-1]).any():
                raise RuntimeError("Invalid kernel indices/order")
            if not torch.equal(ids[target][i.long()], ids[source][j.long()]):
                raise RuntimeError("Cross-sample convolution edge")
            self.stats.append(dict(source=source, target=target, radius=radius,
                                   queries=n, triplets=i.numel(),
                                   mean_neighbors=float(counts.float().mean()),
                                   max_neighbors=int(counts.max())))
        return i, j, k, offsets, n

    def forward(self, feats, data_dict):
        points = data_dict["points"]
        lengths = data_dict["lengths"]
        if len(points) != 4 or len(lengths) != 4:
            raise ValueError("Expected four point tables and lengths")
        if feats.dtype != torch.float32 or feats.ndim != 2 or feats.shape != (len(points[0]), 1):
            raise ValueError("P1 currently requires float32 (N0,1) input features")
        ids, sizes = [], []
        for p, l in zip(points, lengths):
            l = l.to(device=p.device, dtype=torch.long)
            if p.device != feats.device or p.dtype != torch.float32 or p.ndim != 2 or p.shape[1] != 3:
                raise ValueError("Expected float32 (N,3) points on feature device")
            if l.ndim != 1 or (l <= 0).any() or int(l.sum()) != len(p):
                raise ValueError("Invalid sample lengths")
            if sizes and l.numel() != sizes[0].numel():
                raise ValueError("Sample count differs across levels")
            if not torch.isfinite(p).all():
                raise ValueError("Non-finite coordinates")
            sizes.append(l)
            ids.append(torch.repeat_interleave(torch.arange(len(l), device=p.device), l))
        self.stats = []
        out = []
        x = feats
        # Rulebooks live only for this forward. No stale augmented-batch cache.
        for s, stage in enumerate(self.stages):
            source = max(0, s - 1)
            radius = self.spec["radii"][0] if s == 0 else self.spec["cross_radii"][s - 1]
            rule = self._rule(points, ids, sizes, source, s, radius)
            x = stage[0](x, rule, cross=s > 0)
            if len(stage) > 1:
                same = self._rule(points, ids, sizes, s, s, self.spec["radii"][s])
                for block in stage[1:]:
                    x = block(x, same, cross=False)
            if x.shape != (len(points[s]), (128, 256, 512, 1024)[s]) or not torch.isfinite(x).all():
                raise RuntimeError(f"Invalid output at level {s}")
            out.append(x)
        return out
