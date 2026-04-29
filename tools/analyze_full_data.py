#!/usr/bin/env python
"""Full-data statistical analysis for competition server.

Uses schema.json vocab sizes (server-provided, accurate) as ground truth.
Feature sparsity (avg samples per unique ID) is estimated via formula:

  avg_per_unique = estimated_total_occurrences / vocab

  Scalar features:    estimated = total_rows * (1 - missing_pct/100)
  Multi-value features: estimated = total_rows * avg_vals_per_row (sampled)
  Sequence features:  estimated = total_rows * avg_seq_len (exact, full-data)

Only label distribution and sequence lengths require full-data streaming.
Dense stats and multi-value averaging use a light sample (~20K rows).

Usage:
    python tools/analyze_full_data.py \
        --data_dir /path/to/data --schema_path schema.json \
        --output_dir /path/to/logs --sample 20000
"""

import argparse, json, os, sys, time, glob
from collections import Counter

import numpy as np
import pyarrow.parquet as pq


def _is_list_type(arrow_field):
    return str(arrow_field.type).startswith('list')


def analyze(args):
    data_dir = args.data_dir
    schema_path = args.schema_path
    output_dir = args.output_dir
    sample = args.sample

    # ---- Load schema ----
    with open(schema_path) as f:
        schema = json.load(f)

    # ---- Find parquet files ----
    files = sorted(glob.glob(os.path.join(data_dir, '*.parquet')))
    if not files:
        print(f"[ERROR] No parquet files in {data_dir}")
        sys.exit(1)

    # Build column index from first file
    pf = pq.ParquetFile(files[0])
    names = pf.schema_arrow.names
    col_map = {name: i for i, name in enumerate(names)}
    arrow_fields = {i: pf.schema_arrow.field(i) for i in range(len(names))}

    # Count total rows
    total_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    n_files = len(files)
    print(f"Data: {n_files} file(s), ~{total_rows:,} total rows")

    # ============================================================
    # 1. Label distribution (FULL data, streaming)
    # ============================================================
    print(f"\n[1/5] Label distribution (full data)...")
    t0 = time.time()
    label_counts = Counter()
    rows_read = 0
    for f in files:
        pf_i = pq.ParquetFile(f)
        for rg in range(pf_i.metadata.num_row_groups):
            batch = pf_i.read_row_group(rg, columns=['label_type'])
            lt = batch.column(0).fill_null(0).to_numpy().astype(np.int64)
            for v in lt:
                label_counts[int(v)] += 1
            rows_read += batch.num_rows

    pos_count = label_counts.get(2, 0)
    neg_count = rows_read - pos_count
    pos_ratio = pos_count / rows_read * 100
    print(f"  Read {rows_read:,} rows in {time.time()-t0:.1f}s")
    print(f"  Positive: {pos_count:,} ({pos_ratio:.2f}%)")
    print(f"  Negative: {neg_count:,} ({100-pos_ratio:.2f}%)")
    print(f"  Ratio:    1:{neg_count/max(pos_count,1):.1f}")

    # ============================================================
    # 2. Sequence lengths (FULL data, streaming)
    #    Moved before sparsity so seq features can use exact
    #    avg_seq_len in the formula.
    # ============================================================
    print(f"\n[2/5] Sequence lengths (full data)...")
    t0 = time.time()

    seq_stats = {}
    for domain, cfg in schema['seq'].items():
        prefix = cfg['prefix']
        ts_fid = cfg['ts_fid']
        sideinfo_fids = [f for f, _ in cfg['features'] if f != ts_fid]
        if not sideinfo_fids:
            continue
        first_col = f'{prefix}_{sideinfo_fids[0]}'
        ci = col_map.get(first_col)
        if ci is None:
            print(f"  {domain}: column {first_col} not found, skipping")
            continue

        all_lens = []
        non_empty = 0
        for f in files:
            pf_i = pq.ParquetFile(f)
            for rg in range(pf_i.metadata.num_row_groups):
                batch = pf_i.read_row_group(rg, columns=[first_col])
                col = batch.column(0)
                for i in range(batch.num_rows):
                    v = col[i].as_py()
                    ln = len(v) if v else 0
                    all_lens.append(ln)
                    if ln > 0:
                        non_empty += 1
        arr = np.array(all_lens)
        non_empty_arr = arr[arr > 0]

        seq_stats[domain] = {
            'n_features': len(sideinfo_fids),
            'non_empty_pct': round(non_empty / len(all_lens) * 100, 1),
            'len_mean': round(float(non_empty_arr.mean()) if len(non_empty_arr) > 0 else 0, 1),
            'len_p50': round(float(np.percentile(arr, 50)), 1),
            'len_p75': round(float(np.percentile(arr, 75)), 1),
            'len_p90': round(float(np.percentile(arr, 90)), 1),
            'len_p99': round(float(np.percentile(arr, 99)), 1),
            'len_max': int(arr.max()) if len(arr) > 0 else 0,
        }
        print(f"  {domain}: n={len(all_lens):,}, non_empty={seq_stats[domain]['non_empty_pct']}%, "
              f"p50={seq_stats[domain]['len_p50']}, p75={seq_stats[domain]['len_p75']}, "
              f"p90={seq_stats[domain]['len_p90']}, max={seq_stats[domain]['len_max']}")

    print(f"  Done in {time.time()-t0:.1f}s")

    # ============================================================
    # 3. Feature sparsity (formula-based, uses schema vocab)
    #
    #    avg_per_unique = estimated_total_occurrences / vocab
    #
    #    Light sample (default 20K rows) only needed for:
    #      - missing rate (scalar / multi-value int features)
    #      - avg values per row (multi-value int features)
    #    Sequence features use exact avg_seq_len from Section 2.
    # ============================================================
    if sample <= 0:
        sample = 20000
    sample_limit = min(total_rows, sample)

    print(f"\n[3/5] Feature sparsity (sample {sample_limit:,} rows, "
          f"formula: total_est / vocab)...")
    t0 = time.time()

    # ---- Lightweight sample: count values per row, not store them ----
    # Per-feature accumulators: (total_vals_in_sample, non_empty_rows_in_sample)
    feat_sample_acc = {}  # (group_key, fid) -> [total_vals, non_empty]

    sampled_rows = 0
    for f in files:
        if sampled_rows >= sample_limit:
            break
        pf_i = pq.ParquetFile(f)
        for batch in pf_i.iter_batches(batch_size=min(10000, sample_limit - sampled_rows)):
            if sampled_rows >= sample_limit:
                break
            B = batch.num_rows

            # Process all user_int columns in this batch
            for fid, vs, dim in schema['user_int']:
                col_name = f'user_int_feats_{fid}'
                ci = col_map.get(col_name)
                if ci is None:
                    continue
                col = batch.column(ci)
                total_vals = 0
                non_empty = 0
                for i in range(B):
                    v = col[i].as_py()
                    if v is None:
                        continue
                    if isinstance(v, list):
                        if v:
                            total_vals += len(v)
                            non_empty += 1
                    elif v > 0:
                        total_vals += 1
                        non_empty += 1
                key = ('user_int', fid)
                if key in feat_sample_acc:
                    feat_sample_acc[key][0] += total_vals
                    feat_sample_acc[key][1] += non_empty
                else:
                    feat_sample_acc[key] = [total_vals, non_empty]

            # Process all item_int columns in this batch
            for fid, vs, dim in schema['item_int']:
                col_name = f'item_int_feats_{fid}'
                ci = col_map.get(col_name)
                if ci is None:
                    continue
                col = batch.column(ci)
                total_vals = 0
                non_empty = 0
                for i in range(B):
                    v = col[i].as_py()
                    if v is None:
                        continue
                    if isinstance(v, list):
                        if v:
                            total_vals += len(v)
                            non_empty += 1
                    elif v > 0:
                        total_vals += 1
                        non_empty += 1
                key = ('item_int', fid)
                if key in feat_sample_acc:
                    feat_sample_acc[key][0] += total_vals
                    feat_sample_acc[key][1] += non_empty
                else:
                    feat_sample_acc[key] = [total_vals, non_empty]

            sampled_rows += B

    print(f"  Sampled {sampled_rows:,} rows in {time.time()-t0:.1f}s")

    # ---- Compute user_int / item_int sparsity ----
    feature_stats = []

    for group_name, group_key in [('user_int', 'user_int'), ('item_int', 'item_int')]:
        for fid, vs, dim in schema[group_key]:
            key = (group_name, fid)
            acc = feat_sample_acc.get(key, [0, 0])
            total_vals_sample, non_empty_sample = acc

            # Average values per row (from sample)
            avg_vals_per_row = total_vals_sample / max(sampled_rows, 1)
            # Estimated total occurrences in full dataset
            estimated_total = total_rows * avg_vals_per_row
            # avg samples per unique ID (using schema's accurate vocab)
            est_avg = round(estimated_total / max(vs, 1), 1)
            missing_pct = round((sampled_rows - non_empty_sample) / max(sampled_rows, 1) * 100, 1)

            feature_stats.append({
                'group': group_name, 'fid': fid, 'vocab': vs, 'dim': dim,
                'estimated_total_vals': round(estimated_total, 0),
                'avg_vals_per_row': round(avg_vals_per_row, 2),
                'avg_per_unique': est_avg,
                'missing_pct': missing_pct,
            })

    # ---- Sequence feature sparsity (uses exact avg_seq_len from Section 2) ----
    for domain in sorted(seq_stats.keys()):
        cfg = schema['seq'][domain]
        ts_fid = cfg['ts_fid']
        sideinfo_fids = [f for f, _ in cfg['features'] if f != ts_fid]
        avg_seq_len = seq_stats[domain]['len_mean']
        non_empty_pct = seq_stats[domain]['non_empty_pct']

        seq_feat_stats = []
        for fid in sideinfo_fids:
            vs = dict(cfg['features']).get(fid, 0)
            # Effective avg_seq_len accounting for empty sequences
            effective_avg_len = avg_seq_len * non_empty_pct / 100 if non_empty_pct > 0 else 0
            estimated_total = total_rows * effective_avg_len
            est_avg = round(estimated_total / max(vs, 1), 1)
            seq_feat_stats.append({
                'fid': fid, 'vocab': vs,
                'estimated_total_vals': round(estimated_total, 0),
                'avg_per_unique': est_avg,
            })

        seq_stats[domain]['features'] = seq_feat_stats

    # ---- Dense features (light sample) ----
    dense_stats = []
    for fid, dim in schema['user_dense']:
        col_name = f'user_dense_feats_{fid}'
        if col_name not in col_map:
            continue
        # Re-read a small sample just for dense stats
        all_lens = []
        sampled_dense = 0
        for f in files:
            if sampled_dense >= sample_limit:
                break
            pf_i = pq.ParquetFile(f)
            for batch in pf_i.iter_batches(batch_size=min(5000, sample_limit - sampled_dense),
                                           columns=[col_name]):
                if sampled_dense >= sample_limit:
                    break
                col = batch.column(0)
                for i in range(batch.num_rows):
                    v = col[i].as_py()
                    all_lens.append(len(v) if v else 0)
                sampled_dense += batch.num_rows

        dense_stats.append({
            'fid': fid, 'dim': dim,
            'missing_pct': round(all_lens.count(0) / max(len(all_lens), 1) * 100, 1),
            'avg_len': round(np.mean(all_lens), 1) if all_lens else 0,
            'max_len': max(all_lens) if all_lens else 0,
        })

    print(f"  user_int + item_int: {len(feature_stats)} features computed")
    print(f"  sequence features: {sum(len(ss['features']) for ss in seq_stats.values())} features computed")
    print(f"  user_dense: {len(dense_stats)} features")

    # ============================================================
    # 4. Summary printout
    # ============================================================
    print(f"\n{'='*60}")
    print(f"  Feature Sparsity (avg samples per unique ID)")
    print(f"  Formula: total_rows * avg_vals_per_row / vocab")
    print(f"{'='*60}")
    sorted_stats = sorted(feature_stats, key=lambda x: x['avg_per_unique'])
    high_risk = [s for s in sorted_stats if s['avg_per_unique'] < 5]
    med_risk = [s for s in sorted_stats if 5 <= s['avg_per_unique'] < 20]
    low_risk = [s for s in sorted_stats if 20 <= s['avg_per_unique'] < 100]
    safe = [s for s in sorted_stats if s['avg_per_unique'] >= 100]

    print(f"\n  Summary: HIGH={len(high_risk)}, MED={len(med_risk)}, "
          f"low={len(low_risk)}, safe={len(safe)}")

    print(f"\n  Per-feature detail (sorted by avg_per_unique, worst first):")
    print(f"  {'group':<8s} {'fid':>4s}  {'vocab':>10s}  {'avg/v':>8s}  {'miss%':>5s}  {'risk':>6s}")
    for s in sorted_stats:
        if s['avg_per_unique'] < 5:
            risk = "HIGH"
        elif s['avg_per_unique'] < 20:
            risk = "MED"
        elif s['avg_per_unique'] < 100:
            risk = "low"
        else:
            risk = "-"
        print(f"  {s['group']:<8s} {s['fid']:>4d}  {s['vocab']:>10,}  "
              f"{s['avg_per_unique']:>8.1f}  {s['missing_pct']:>4.0f}%  {risk:>6s}")

    # Sequence summary
    print(f"\n{'='*60}")
    print(f"  Sequence Length Summary (full data, {rows_read:,} rows)")
    print(f"{'='*60}")
    print(f"  {'domain':<8s} {'%':>5s}  {'p50':>8s} {'p75':>8s} {'p90':>8s} {'p99':>8s} {'max':>8s}")
    for domain, ss in seq_stats.items():
        print(f"  {domain:<8s} {ss['non_empty_pct']:>4.0f}% "
              f"{ss['len_p50']:>8.0f} {ss['len_p75']:>8.0f} "
              f"{ss['len_p90']:>8.0f} {ss['len_p99']:>8.0f} {ss['len_max']:>8d}")

    print(f"\n  Recommended --seq_max_lens (capture ~p75, rounded to power of 2):")
    recs = []
    for domain, ss in seq_stats.items():
        target = max(ss['len_p75'], 256)
        r = 256
        while r < target:
            r *= 2
        recs.append(f"{domain}:{r}")
    print(f"  {'  '.join(recs)}")

    # Per-domain sequence feature sparsity
    print(f"\n  Sequence feature sparsity detail:")
    for domain, ss in seq_stats.items():
        feats = ss['features']
        print(f"\n  --- {domain} ({len(feats)} feats) ---")
        print(f"  {'fid':>5s}  {'vocab':>12s}  {'est_total':>12s}  {'avg/v':>8s}  {'risk':>6s}")
        for f in sorted(feats, key=lambda x: x['avg_per_unique']):
            if f['avg_per_unique'] < 5:
                risk = "HIGH"
            elif f['avg_per_unique'] < 20:
                risk = "MED"
            elif f['avg_per_unique'] < 100:
                risk = "low"
            else:
                risk = "-"
            print(f"  {f['fid']:>5d}  {f['vocab']:>12,}  {f['estimated_total_vals']:>12,.0f}  "
                  f"{f['avg_per_unique']:>8.1f}  {risk:>6s}")
        risky = [f for f in feats if f['avg_per_unique'] < 20]
        v_range = (min(f['vocab'] for f in feats), max(f['vocab'] for f in feats))
        a_range = (min(f['avg_per_unique'] for f in feats), max(f['avg_per_unique'] for f in feats))
        print(f"  Summary: vocab {v_range[0]:,}~{v_range[1]:,}, "
              f"avg/v {a_range[0]:.1f}~{a_range[1]:.1f}, risky={len(risky)}/{len(feats)}")

    # ============================================================
    # 5. Dense feature detail
    # ============================================================
    print(f"\n{'='*60}")
    print(f"  User Dense Features")
    print(f"{'='*60}")
    print(f"  {'fid':>5s}  {'dim':>6s}  {'missing%':>8s}  {'avg_len':>8s}  {'max_len':>8s}")
    for d in dense_stats:
        print(f"  {d['fid']:>5d}  {d['dim']:>6d}  {d['missing_pct']:>7.1f}%  {d['avg_len']:>8.1f}  {d['max_len']:>8d}")

    # ============================================================
    # 6. Parameter Estimate
    # ============================================================
    EMB_DIM = 64
    print(f"\n{'='*60}")
    print(f"  Parameter Estimate (emb_dim={EMB_DIM})")
    print(f"{'='*60}")

    all_feats_for_est = []
    for s in feature_stats:
        all_feats_for_est.append((s['group'], s['fid'], s['vocab']))
    for domain, ss in seq_stats.items():
        for fs in ss['features']:
            all_feats_for_est.append((domain, fs['fid'], fs['vocab']))

    # Time bucket embedding (always kept)
    time_bucket_params = 65 * EMB_DIM  # NUM_TIME_BUCKETS = 65

    for t in [0, 10000, 50000, 100000, 500000, 1000000, 5000000]:
        embed_params, skipped = 0, 0
        for g, fid, vs in all_feats_for_est:
            if t > 0 and vs > t:
                skipped += 1
            else:
                embed_params += (vs + 1) * EMB_DIM
        embed_params += time_bucket_params
        total = embed_params + 6_000_000
        print(f"    threshold={t:>10,}: {total:>16,} params  (skipped {skipped})")

    # ============================================================
    # 7. Save JSON
    # ============================================================
    output = {
        'total_rows': rows_read,
        'label': {'positive': pos_count, 'negative': neg_count,
                  'positive_pct': round(pos_ratio, 2)},
        'features': sorted_stats,
        'dense_features': dense_stats,
        'sequences': {k: {
            'non_empty_pct': v['non_empty_pct'],
            'len_mean': v['len_mean'], 'len_p50': v['len_p50'],
            'len_p75': v['len_p75'], 'len_p90': v['len_p90'],
            'len_p99': v['len_p99'], 'len_max': v['len_max'],
            'n_features': v['n_features'],
            'features': v['features'],
        } for k, v in seq_stats.items()},
    }

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'data_analysis.json')
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved to: {output_path}")

    return output


def main():
    parser = argparse.ArgumentParser(description="Full-data analysis for comp server")
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--schema_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./logs')
    parser.add_argument('--sample', type=int, default=20000,
                        help='Rows sampled for missing-rate / multi-value stats (default 20K)')
    args = parser.parse_args()
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.output_dir = os.environ.get('TRAIN_LOG_PATH', args.output_dir)
    analyze(args)


if __name__ == '__main__':
    main()
