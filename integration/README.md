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

Formal mini training/validation and resumable checkpoint metadata are implemented below; retrieval cache integration follows after selecting the registration model. The fixed neighborhood limits are the same [64,65,74,80] used in existing mini checks, not a fresh calibration.

## Formal P1 mini registration

User-reported real-pair 05 augmented smoke completed 10 steps, with maximum allocated/reserved GPU memory 6.1977/6.8848 GiB. This supports feasibility, not convergence or a worst-case memory guarantee.

`scripts/train_pointcnnpp_registration_mini.py` trains a fresh model on 808 anchors from 05 /mixed, validates on 478 fixed 02 pairs without augmentation, and preserves original Vote_Encoder/KPDecoder. Default budget: 10 epochs, batch 1, 30,000-point cap per frame, original Adam and StepLR parameters. The formal neighborhood limits are **[53,60,68,74]**, matching the recorded registration baseline; earlier feasibility smoke used [64,65,74,80]. These limits affect retained KPConv modules/preprocessing; PointCNN++ independently constructs radius triplets. PointCNN++ debug statistics are disabled for formal training.

First exercise train/validation and complete-epoch resume in an isolated smoke directory:
```bash
cd /workspace/lcrnet-pointcnnpp
git pull --ff-only
python scripts/install_pointcnnpp_adapter.py
python -m unittest discover -s tests -v
python scripts/train_pointcnnpp_registration_mini.py --epochs 2 --smoke-batches 2 --max-epochs-this-run 1
python scripts/train_pointcnnpp_registration_mini.py --epochs 2 --smoke-batches 2 --max-epochs-this-run 1 --resume
```

The two commands use registration_smoke/, validate on two pairs each epoch, and must not be reported as full validation results. If rerunning an existing smoke experiment, use a fresh --run-name or resume the matching run. The GPU implementation of this new training/validation loop still requires these server checks.

After successful smoke, start the formal run:
```bash
python scripts/train_pointcnnpp_registration_mini.py --epochs 10
```
Resume after interruption:
```bash
python scripts/train_pointcnnpp_registration_mini.py --epochs 10 --resume
```
Optionally stop at a completed epoch boundary by adding --max-epochs-this-run 1 to either command. Keep the target --epochs unchanged when resuming.

Output: /workspace/lcrnet-output/stage2-pointcnnpp/registration/. Fresh runs refuse an existing directory. Checkpoints are last.pth.tar and best-val-RR.pth.tar; no per-epoch weight accumulation. Last stores current model, Adam, scheduler, random states, metrics history, best model and full config. It is saved atomically after each complete epoch. An interrupted epoch repeats; CSV/summary/best are regenerated from last on resume. This duplicates best weights in last intentionally to recover consistent best artifacts after an interrupted write. Check output disk space before running; the script requires 3 GiB free at epoch boundaries. No all-sequence feature cache is created.

Validation runs at epochs 5/10, and at the target final epoch; smoke runs validate every epoch. Best selection maximizes RR, ties minimize all-pair RTE then RRE. RR uses the original evaluator thresholds. CSV records all-pair means for errors; no success-only filtering. Undefined PIR/IR means for empty matches count as zero precision and are counted separately. Non-finite pose errors, losses or gradients stop the run. 02 remains a weight-selection validation set.

metrics.csv stores mean training losses, validation RR/RRE/RTE/PIR/IR, timings and allocated/reserved GPU peaks for training and validation separately. config.json records architecture, augmentation, optimizer, dataset metadata fingerprint, source hashes and environment. Resume checks configuration, code hashes and metadata; changed training code or target budget is rejected rather than silently mixed.

Sample loading/collation is single-process in this entry for predictable RNG restoration. This differs from the baseline's worker configuration, so wall-clock speed is not an encoder speed comparison. Validation uses a fixed separate seed, restoring training RNG afterward; order/seeding need not reproduce the baseline training trajectory exactly. Same data protocol and training hyperparameters support the mini accuracy comparison; report adapter LayerNorm/bottleneck design as part of the change.

CPU CI tests exercise serialized Adam/StepLR/RNG resume against an uninterrupted optimization trajectory, and regeneration of best weights from the authoritative checkpoint. GPU validation, best model accuracy and long-run stability are not established by CPU tests. Retrieval checkpoint/cache integration remains a subsequent task after selecting the P1 registration model.

## Completed P1 training and paired recheck

User-reported P1 training completed 10 epochs. Selection chose epoch 5: RR 476/478 = 0.9958158996, all-pair RTE 0.06437445 m and RRE 0.23002082 deg. Epoch 10: RR 475/478 = 0.9937238494, RTE 0.06340422 m and RRE 0.21142628 deg. These are original training-validation values. No independent test has been performed.

Run the new common-input recheck first on two pairs:
```bash
cd /workspace/lcrnet-pointcnnpp
git pull --ff-only
python scripts/install_pointcnnpp_adapter.py
python scripts/compare_pointcnnpp_registration_mini.py --limit 2
```
After the diagnostic succeeds, run all 478:
```bash
python scripts/compare_pointcnnpp_registration_mini.py
```
Default output is stage2-pointcnnpp/registration/paired-recheck/; diagnostic goes under its smoke/ child. Existing output directories are refused. Use a fresh --output path to repeat. Original training files and baseline outputs are preserved.

The script loads B0 epoch-10 and P1 selected checkpoints with strict model-state checks; P1 structure comes from its checkpoint config. Each pair is sampled once with seed 7351+100000+pair_index, then both models consume the same point tensors and pyramid, with [53,60,68,74] neighborhood caps, no augmentation and a 30k-point cap. This shared-input recheck differs in seeding from both original validation runs, so original and recheck metrics are reported separately. B0 checkpoint/config provenance remains anchored in stage1 records; the script checks P1 caps and thresholds before evaluation.

Artifacts:
- paired_results.csv: pair IDs, input hashes, both models' RRE/RTE/RR/PIR/IR and outcome category; flushed incrementally.
- paired_transforms.npz: ground truth and both estimates in CSV order.
- comparison.json / comparison.md: all-pair means/median/P95, success-only means, and matched success/failure counts.
- paired_examples.png: same sampled raw points shown before alignment and after each model's estimate; representative changed/common outcomes.
- p1_training_curves.png, p1_metrics.csv, p1_summary.json, p1_config.json: original P1 training curves and source records copied for provenance.
- protocol.json and manifest.json: protocol, checkpoint epochs/SHA-256 and artifact hashes.

Recheck is inference only and does not modify weights. No per-model speedup is inferred; both models stay on the GPU and this tool is not a fair efficiency benchmark. Empty-match PIR/IR means count as zero and are flagged per pair; non-finite pose errors fail explicitly. Final report complete=true requires 478 pairs. Hash manifests support transfer verification; they are not an external checkpoint backup. Copy selected weights and report artifacts to external storage separately.

CPU tests verify all-pair versus success-only denominators and zero-success handling. GPU loading, plotting and common-input inference still require the server diagnostic. Retrieval integration and disk-space estimation for new all-sequence features remain subsequent work.

## P1 retrieval: align B0 protocol and measure cost before full extraction

The retrieval entry scripts/lcrnet_retrieval_mini.py now selects KPConv or PointCNN++ from the registration checkpoint. P1 uses the selected epoch-5 registration checkpoint; strictly loads encoder.* including its structural extra state, freezes it, keeps it in eval mode and trains only NetVLAD. Training/validation continue using the existing B0 half-online triplet and sampled-rank1 implementations.

Alignment with B0: 05 train (2700 usable overlap records), 02 validation (4450), seed 7351, batch 1, 3 positives/3 negatives, FP16 disk features converted to FP32 for training, Adan and existing scheduler/loss settings, target 10 epochs, highest sampled rank-1 with lower val loss as tie-break. Retrieval preprocessing keeps B0 limits [64,65,74,80]; these are intentionally distinct from the registration caps. Anchor augmentation, candidate sampling and nearest-positive-vs-nearest-negative rank-1 definition remain as in B0. Reference B0 rank-1 is 0.995955, not a guaranteed P1 target and not full-sequence Recall@1 or AUC.

P1 cache is under /workspace/mini_dataset/feature(pointcnnpp4)/<descriptor hash>/<checkpoint hash prefix>-fp16/. Descriptor includes encoder spec/source hashes, preprocessing source/settings and torch version. P1 training output defaults to /workspace/lcrnet-output/stage2-pointcnnpp/loop_detection/. B0 cache layout and baseline resume config stay compatible. Re-run the adapter installer after pulling.

### Gate 1: pilot extraction and space/time report

```bash
cd /workspace/lcrnet-pointcnnpp
git pull --ff-only
python scripts/install_pointcnnpp_adapter.py
python scripts/lcrnet_retrieval_mini.py prepare
python scripts/lcrnet_retrieval_mini.py preextract --checkpoint /workspace/lcrnet-output/stage2-pointcnnpp/registration/best-val-RR.pth.tar --limit 20 --workers 2
```

P1 pilot selects frames spread through the full 02/05 dataset instead of a contiguous prefix. It leaves complete=false, reports elapsed time and rough_full_extraction_hours, then prints per-sequence compression-based storage estimates, free capacity and estimated_fits. Pilot files are reused in full extraction. Estimates include 30% remaining-cache margin and 4 GiB reserve but are empirical, not a bound; full extraction also checks free space before each new file. Repeat the report without GPU extraction:
```bash
python scripts/lcrnet_retrieval_mini.py space --checkpoint /workspace/lcrnet-output/stage2-pointcnnpp/registration/best-val-RR.pth.tar
```
Do not start full extraction if missing_sequences is nonempty or estimated_fits=false. Review capacity on the checkpoint/output filesystem too. The historical remaining 17 GB is not current evidence.

### Gate 2: full features, retrieval train/val smoke, then 10 epochs

After storage review:
```bash
python scripts/lcrnet_retrieval_mini.py preextract --checkpoint /workspace/lcrnet-output/stage2-pointcnnpp/registration/best-val-RR.pth.tar --workers 2
python scripts/lcrnet_retrieval_mini.py train --checkpoint /workspace/lcrnet-output/stage2-pointcnnpp/registration/best-val-RR.pth.tar --epochs 1 --smoke-batches 2 --run-name loop_detection_check
python scripts/lcrnet_retrieval_mini.py train --checkpoint /workspace/lcrnet-output/stage2-pointcnnpp/registration/best-val-RR.pth.tar --epochs 10 --run-name loop_detection
```
Resume the formal run with the same command plus --resume (and optionally --max-epochs-this-run 1 to stop at a complete epoch boundary). Selected registration checkpoint and cache descriptor are checked when resuming. P1 metrics include allocated/reserved memory per epoch. As with existing B0 retrieval, an interrupted epoch repeats.

Time budget: B0 10-epoch retrieval training/validation was 4.291 hours on the user's server. P1 initially budget roughly 4-6 hours for training, plus separately measured extraction time; this is a planning allowance, not a speed claim. Pilot extraction estimates are noisy because of compilation, small samples and existing cache hits. After the first complete P1 epoch, its estimated_remaining_hours is more useful than transferring B0 timing. Retrieval storage can be large; do not delete B0 features to make room without a separate retention/backup decision.

CPU tests validate cache separation/manifest mismatch handling and storage gates. P1 feature extraction and retrieval GPU train/validation smoke remain to be run on the server. Accuracy is measured after training; matching B0 protocol does not promise equal or better rank-1.
