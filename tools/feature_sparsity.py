#!/usr/bin/env python
"""Analyze feature cardinality vs effective sample count.
Key metric: avg_samples_per_value = total_occurrences / vocab
  - >100: well-trained, important
  - 10-100: marginal
  - <10: noisy, high overfitting risk
"""

import os, sys, json
from collections import Counter

import pyarrow.parquet as pq

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

schema_path = os.path.join(PROJECT_DIR, 'data', 'schema.json')
parquet_path = os.path.join(PROJECT_DIR, 'data', 'demo_data.parquet')

with open(schema_path) as f:
    schema = json.load(f)

pf = pq.ParquetFile(parquet_path)
batch = pf.read_row_group(0)
B = batch.num_rows
names = pf.schema_arrow.names
col_map = {name: i for i, name in enumerate(names)}

# Collect all int + sequence features
all_stats = []  # [(group, fid, vocab, total_vals, unique_vals, avg_per_unique)]

for fid, vs, dim in schema['user_int']:
    col_name = f'user_int_feats_{fid}'
    if col_name not in col_map:
        continue
    col = batch.column(col_map[col_name])
    all_vals = []
    for i in range(B):
        v = col[i].as_py()
        if v is None:
            continue
        if isinstance(v, list):
            all_vals.extend(v)
        elif v > 0:
            all_vals.append(v)
    total = len(all_vals)
    unique = len(set(all_vals))
    avg = total / max(unique, 1)
    all_stats.append(('user_int', fid, vs, total, unique, avg))

for fid, vs, dim in schema['item_int']:
    col_name = f'item_int_feats_{fid}'
    if col_name not in col_map:
        continue
    col = batch.column(col_map[col_name])
    all_vals = []
    for i in range(B):
        v = col[i].as_py()
        if v is None:
            continue
        if isinstance(v, list):
            all_vals.extend(v)
        elif v > 0:
            all_vals.append(v)
    total = len(all_vals)
    unique = len(set(all_vals))
    avg = total / max(unique, 1)
    all_stats.append(('item_int', fid, vs, total, unique, avg))

for domain, cfg in schema['seq'].items():
    prefix = cfg['prefix']
    for fid, vs in cfg['features']:
        col_name = f'{prefix}_{fid}'
        if col_name not in col_map:
            continue
        col = batch.column(col_map[col_name])
        all_vals = []
        for i in range(B):
            v = col[i].as_py()
            if v:
                all_vals.extend(v)
        total = len(all_vals)
        unique = len(set(all_vals))
        avg = total / max(unique, 1)
        all_stats.append((domain, fid, vs, total, unique, avg))

# Sort by avg_per_unique (ascending = most risky)
all_stats.sort(key=lambda x: x[5])

print("=" * 95)
print("  Feature Sparsity Analysis: avg samples per unique value")
print("    (based on demo data, 800 rows)")
print("=" * 95)
print(f"  {'Feature':<18s} {'fid':>5s} {'vocab':>10s} {'total_vals':>12s} {'unique':>10s} {'avg/uniq':>10s} {'risk':>8s}")
print(f"  {'-'*18} {'-'*5} {'-'*10} {'-'*12} {'-'*10} {'-'*10} {'-'*8}")

for group, fid, vs, total, unique, avg in all_stats:
    if avg < 5:
        risk = "HIGH"
    elif avg < 20:
        risk = "MEDIUM"
    elif avg < 100:
        risk = "low"
    else:
        risk = "safe"
    print(f"  {group:<18s} {fid:>5d} {vs:>10,} {total:>12,} {unique:>10,} {avg:>10.1f} {risk:>8s}")

# Summary of the expensive 3
print(f"\n{'='*95}")
print("  The 'expensive 3' (500K-1M vocab) - detail")
print("=" * 95)
for group, fid, vs, total, unique, avg in all_stats:
    if fid in [23, 74, 22] and group in ['seq_d', 'seq_b']:
        emb_params = (vs + 1) * 64
        print(f"  {group} fid={fid}: vocab={vs:,}, total_vals={total:,}, unique={unique:,}")
        print(f"    avg_samples_per_value={avg:.1f}, effective_ratio={unique/vs*100:.2f}%")
        print(f"    embedding_params={emb_params:,} ({emb_params/1e6:.1f}M)")
        if avg < 5:
            print(f"    >> HIGH OVERFITTING RISK - consider reducing emb_skip_threshold")
        elif avg < 20:
            print(f"    >> Moderate - could benefit from reinit or higher dropout")
        else:
            print(f"    >> Well-trained - keep this feature")
