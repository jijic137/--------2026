#!/usr/bin/env python
"""Analyze params vs emb_skip_threshold + GPU memory estimation."""

import os, sys, json, math
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

schema_path = os.path.join(PROJECT_DIR, 'data', 'schema.json')
with open(schema_path) as f:
    schema = json.load(f)

EMB_DIM = 64

# Collect ALL features with their vocab sizes
all_features = []
# user_int
for fid, vs, dim in schema['user_int']:
    all_features.append(('user_int', fid, vs, dim))
# item_int
for fid, vs, dim in schema['item_int']:
    all_features.append(('item_int', fid, vs, dim))
# sequences
for domain, cfg in schema['seq'].items():
    ts_fid = cfg['ts_fid']
    for fid, vs in cfg['features']:
        if fid != ts_fid:
            all_features.append((domain, fid, vs, 1))

all_features.sort(key=lambda x: -x[2])  # sort by vocab desc

# Compute params at each threshold
thresholds = [0, 10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000]

print("=" * 80)
print("  emb_skip_threshold vs Parameter Count")
print("=" * 80)
print(f"  {'threshold':>12s}  {'kept':>5s}  {'skipped':>7s}  {'embed_params':>16s}  {'total_params':>16s}  {'vs baseline':>12s}")
print(f"  {'-'*12}  {'-'*5}  {'-'*7}  {'-'*16}  {'-'*16}  {'-'*12}")

for t in thresholds:
    kept = 0
    skipped = 0
    embed_params = 0
    for group, fid, vs, dim in all_features:
        if t > 0 and vs > t:
            skipped += 1
        else:
            kept += 1
            embed_params += (vs + 1) * EMB_DIM
    total_params = embed_params + 6_000_000  # ~6M non-embedding params
    if t == 0:
        baseline = total_params
    pct = total_params / baseline * 100
    print(f"  {t:>12,}  {kept:>5d}  {skipped:>7d}  {embed_params:>16,}  {total_params:>16,}  {pct:>11.1f}%")

# Show the top features that would be kept at threshold=500000
print(f"\n{'='*80}")
print("  Features with 10K < vocab <= 500K (would be SKIPPED at threshold=500K)")
print("=" * 80)
print(f"  {'group':<12s} {'fid':>5s} {'vocab':>12s} {'params':>14s}")
print(f"  {'-'*45}")
top_features = [(g, f, v, (v+1)*EMB_DIM) for g, f, v, d in all_features if 10000 < v <= 500000]
top_features.sort(key=lambda x: -x[3])
for g, f, v, p in top_features:
    print(f"  {g:<12s} {f:>5d} {v:>12,} {p:>14,}")

# Show the VERY top kept features at threshold=1M (current setting)
print(f"\n{'='*80}")
print("  Features with 500K < vocab <= 1M (KEPT at threshold=1M, but expensive)")
print("=" * 80)
print(f"  {'group':<12s} {'fid':>5s} {'vocab':>12s} {'params':>14s}")
print(f"  {'-'*45}")
top_kept = [(g, f, v, (v+1)*EMB_DIM) for g, f, v, d in all_features if 500000 < v <= 1000000]
top_kept.sort(key=lambda x: -x[3])
total_kept = sum(p for _, _, _, p in top_kept)
for g, f, v, p in top_kept:
    print(f"  {g:<12s} {f:>5d} {v:>12,} {p:>14,}")
print(f"  {'':>12s} {'':>5s} {'total':>12s} {total_kept:>14,}")

# ---- GPU Memory Estimate ----
print(f"\n{'='*80}")
print("  GPU Memory Estimate (training, float32, threshold=1M)")
print("=" * 80)

D_MODEL = 96
# At threshold=1M: embed=155M, total=161M
MODEL_PARAMS = 161_000_000
NON_EMBED_PARAMS = 6_000_000

for bs in [256, 512]:
    for seq_lens_str, seq_lens in [
        ("256/256/256/256", [256, 256, 256, 256]),
        ("256/256/512/512", [256, 256, 512, 512]),
        ("512/512/512/512", [512, 512, 512, 512]),
        ("512/512/512/1024", [512, 512, 512, 1024]),
    ]:
        # Model params (float32): embedding + dense
        model_mem = MODEL_PARAMS * 4 / (1024**3)  # GB

        # Optimizer states:
        # Adagrad (embedding): 1 accumulator per param
        # AdamW (dense): 2 moment buffers per param
        optim_mem = (MODEL_PARAMS * 4 + NON_EMBED_PARAMS * 4 * 2) / (1024**3)

        # Activations (rough):
        # Token tensors: each domain [B, L, D] * 2 (fw+bw)
        seq_act = 0
        for L in seq_lens:
            seq_act += bs * L * D_MODEL * 4 * 2
            # Self-attention QK^T: B * heads * L * L * float32 * 2
            seq_act += bs * 4 * L * L * 4 * 2
        seq_act_gb = seq_act / (1024**3)

        # NS + int/dense feature activations
        other_act_gb = bs * 882 * 64 * 4 * 2 / (1024**3)  # embedding lookup

        # Embedding gradient accumulation (Adagrad) during backward
        embed_grad_gb = MODEL_PARAMS * 4 / (1024**3)

        total_gb = model_mem + optim_mem + seq_act_gb + other_act_gb + embed_grad_gb + 0.5  # +0.5G overhead

        print(f"  bs={bs:>4d}, lens={seq_lens_str:<20s}  "
              f"model={model_mem:.2f}G  optim={optim_mem:.2f}G  "
              f"seq_act={seq_act_gb:.2f}G  total~{total_gb:.1f}G")
