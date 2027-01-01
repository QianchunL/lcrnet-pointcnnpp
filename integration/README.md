# P1 implementation and smoke tests

The adapter and shared factory are implemented. User-reported RTX 4090 tests passed operator and encoder forward/backward, sample isolation, and full registration optimizer steps on synthetic identity pairs. At 26,327 points per frame (52,654 total), reported registration peaks were 6.4117 GiB allocated / 6.7715 GiB reserved. This is one scan, one synthetic pair, not a worst-case training bound or validation result.

Install model-entry wiring with:
```bash
python scripts/install_pointcnnpp_adapter.py
```
The installer checks the pinned LCR-Net commit, validates all four constructor patches before writing, preserves other mini fixes, and is idempotent. It copies the versioned integration package into the LCR-Net submodule. Re-run after pulling adapter changes. Local submodule modifications are expected and reproducible; no submodule commit pointer changes.

All four entries default to KPConv. Explicit config selects PointCNN++:
```python
cfg.backbone.backbone_type = "pointcnnpp"
cfg.backbone.pointcnnpp = {...}
```
Use scripts/run_with_backbone.py to supply this config to existing entry scripts without manual edits. This launcher selects architecture only; it does not relocate output directories or make existing training scripts safe for P1 long training automatically.

## Fixed first implementation
Output channels 128/256/512/1024; bottleneck widths 32/64/128/256; block depths 1/2/2/2. Each block uses linear reduction, per-point LayerNorm + LeakyReLU, 3³ spatial convolution, LayerNorm + activation, linear expansion, residual addition and LayerNorm + activation. Across levels, the shortcut mean-pools input features over the exact convolution edges, then projects channels. No independent resampling.

Default same-level radii 1.275/2.55/5.1/10.2 m and cross-level radii 1.275/2.55/5.1 m are initial candidates, not tuned or validated settings. Kernel grid size equals radius / radius_scaler_for_kernel_size(3). Geometry is rebuilt per forward; same-level rulebooks are reused within a stage. Empty query neighborhoods fail explicitly. FP32 only for the first smoke. LayerNorm differs from baseline GroupNorm and must be reported as part of the adapter design.

Checkpoint encoder _extra_state stores the structural specification and rejects mismatched settings during strict loading. Debug does not change the structural spec. Full training metadata, output/cache configuration and experiment summaries will be handled in the subsequent training integration; do not start full feature extraction or long training using baseline output paths.

## Server order (from superproject root, py310 active)
```bash
git pull --ff-only
python scripts/install_pointcnnpp_adapter.py
python -m unittest discover -s tests -v
python scripts/smoke_pointcnnpp_operator.py --max-points 2048
python scripts/smoke_pointcnnpp_encoder.py --max-points 2048
python scripts/smoke_pointcnnpp_encoder.py --max-points 4096 --registration
```
Run only after pinned CUTLASS download and Pointelligence extension compilation have succeeded. No checkpoint is loaded or overwritten by these tests. The adapter test constructs two identical real scans with identity transform, deliberately overlapping coordinates to check sample isolation. It compares batched vs separate encoding, checks all four output shapes, finite gradients, parameter updates, and reports rule counts/time/allocated and reserved memory. The registration option uses the original full matching model and loss, preserving Vote_Encoder and KPDecoder. It is a synthetic identity-pair training step, not actual mini validation.

After small tests pass, repeat with --max-points 30000 --registration to assess actual-scale memory; this is a feasibility gate rather than a recommendation to skip incremental testing. Genuine paired-dataset training smoke and retrieval/combined forward tests remain necessary before long runs. Do not claim numerical parity or GPU test success from static checks.

The launcher adds both submodule roots to Python's import path. Existing retrieval and combination constructors are wired to the same factory, but only the registration forward is exercised by the new full-model smoke. Existing retrieval checkpoint hash caching prevents cross-checkpoint reuse, but full architecture/preprocessing cache metadata still needs the later training integration.

## Real 05 augmented-pair training smoke

After the identity-pair tests pass:
```bash
cd /workspace/lcrnet-pointcnnpp
git pull --ff-only
python scripts/install_pointcnnpp_adapter.py
python scripts/smoke_pointcnnpp_real_pairs.py --steps 10 --point-limit 30000
```

The script explicitly requests train sequence [5] from the existing /mixed metadata, keeps baseline augmentation settings and Adam configuration, and initializes a fresh PointCNN++ registration model. No manual config edits, no old optimizer/epoch restoration. Vote_Encoder and KPDecoder participate in training. Point limit applies separately to each frame before augmentation.

Outputs go to a newly created /workspace/lcrnet-output/stage2-pointcnnpp/real-pair-smoke-<UTC timestamp>/ directory. Override with --output-root and --run-name; existing run directories are refused. The baseline output path is rejected. Files: config.json (environment, code revisions, architecture, augmentation, optimizer), steps.jsonl (pair IDs, four-layer lengths, losses, gradient norm, parameter update check, neighborhood statistics, time and memory), summary.json. Runtime failures during the loop write failure.json and preserve completed rows.

No feature extraction, 02 validation, checkpoint selection or saved model weights occur. A short smoke does not assess convergence; different augmented pairs need not yield monotonically decreasing loss. Timing includes the first-call overhead, and the first step includes lazy optimizer state initialization. It is a diagnostic rather than a warmed benchmark.

Formal mini training, validation, resumable checkpoint/output metadata and retrieval cache integration follow after this gate. The fixed neighborhood limits are the same [64,65,74,80] used in existing mini checks, not a fresh calibration.
