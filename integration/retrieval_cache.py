"""Pure cache identity and capacity estimates for mini retrieval."""
import hashlib
import json
from pathlib import Path


def cache_root(data_root, checkpoint_hash, dtype, descriptor=None):
    suffix = "fp16" if dtype == "float16" else "fp32"
    if descriptor is None:
        return Path(data_root) / "feature(kpconv4)" / (checkpoint_hash[:12] + "-" + suffix)
    signature = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()[:12]
    return Path(data_root) / "feature(pointcnnpp4)" / signature / (checkpoint_hash[:12] + "-" + suffix)


def check_manifest(info, checkpoint_hash, dtype, descriptor):
    stored = info.get("feature_dtype")
    if stored == "float16 on disk, float32 during retrieval training":
        stored = "float16"
    if info.get("registration_sha256") != checkpoint_hash or stored != dtype:
        raise RuntimeError("Feature manifest does not match checkpoint/dtype")
    if descriptor is not None and info.get("encoder_descriptor") != descriptor:
        raise RuntimeError("Feature manifest architecture/preprocessing/source mismatch")


def capacity(expected, samples, free_bytes):
    """Per-sequence empirical estimate, 30% margin plus 4 GiB reserve."""
    missing = []
    total, cached = 0., 0
    for seq, count in expected.items():
        sizes = samples.get(seq, [])
        if not sizes:
            missing.append(seq)
            continue
        cached += sum(sizes)
        total += sum(sizes) / len(sizes) * count
    remaining = max(0., total - cached)
    required = remaining * 1.3 + 4 * 2**30
    return {"missing_sequences": missing, "estimated_total_gib": total / 2**30,
            "estimated_remaining_gib": remaining / 2**30,
            "free_gib": free_bytes / 2**30, "required_free_gib_with_margin": required / 2**30,
            "estimated_fits": not missing and free_bytes >= required,
            "note": "Empirical sampled compression estimate, not a bound; reserve 4 GiB plus 30% remaining-cache margin."}
