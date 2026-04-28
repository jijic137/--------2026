"""Feature analysis and statistics for feature engineering.

Usage:
    python tools/analyze_data.py --parquet data/demo_data.parquet --schema data/schema.json
    python tools/analyze_data.py --data_dir data/ --schema data/schema.json --output stats.json

Outputs:
    1. Console summary of key statistics
    2. JSON report with detailed per-feature breakdown
    3. Optional CSV export of WoE / IV values
"""

import argparse
import json
import os
import logging
import math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple, Optional

import pyarrow.parquet as pq


logging.basicConfig(level=logging.INFO, format='%(message)s')


def to_list(val):
    """Convert pyarrow scalar or list to Python object."""
    if val is None:
        return None
    if isinstance(val, list):
        return val
    if hasattr(val, 'as_py'):
        return val.as_py()
    return val


def safe_mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def entropy(probabilities):
    """Compute entropy of a discrete distribution."""
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def compute_woe_iv(pos_counts, neg_counts, total_pos, total_neg, smooth=0.5):
    """Compute WoE and IV for a set of buckets."""
    iv_total = 0.0
    woe_buckets = []
    for pos, neg in zip(pos_counts, neg_counts):
        dist_pos = (pos + smooth) / (total_pos + smooth * len(pos_counts))
        dist_neg = (neg + smooth) / (total_neg + smooth * len(pos_counts))
        if dist_pos <= 0 or dist_neg <= 0:
            continue
        woe = math.log(dist_pos / dist_neg)
        iv = (dist_pos - dist_neg) * woe
        woe_buckets.append({'woe': woe, 'iv_contrib': iv})
        iv_total += iv
    return woe_buckets, iv_total


def analyze_parquet(parquet_path: str, schema_path: str,
                    max_rows: int = 50000) -> dict:
    """Analyze parquet data and return a comprehensive statistics dict."""
    with open(schema_path) as f:
        schema = json.load(f)

    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    sample_rows = min(max_rows, total_rows)
    logging.info(f"Analyzing {parquet_path}: {total_rows} total rows, "
                 f"sampling {sample_rows} rows")

    # Read sample
    batch = pf.read_row_group(0)
    if sample_rows < batch.num_rows:
        batch = batch.slice(0, sample_rows)
    B = batch.num_rows
    col_names = pf.schema_arrow.names
    col_idx = {name: i for i, name in enumerate(col_names)}

    report = {
        'num_rows': total_rows,
        'sample_rows': B,
        'parquet_file': os.path.basename(parquet_path),
    }

    # ---- Label analysis ----
    label_col = batch.column(col_idx['label_type']).to_pylist()
    labels = [1 if v == 2 else 0 for v in label_col]
    pos_count = sum(labels)
    neg_count = B - pos_count
    pos_rate = pos_count / B if B > 0 else 0
    logging.info(f"\n=== Label Distribution ===")
    logging.info(f"  Positive (conversion): {pos_count} ({pos_rate:.4%})")
    logging.info(f"  Negative: {neg_count} ({1 - pos_rate:.4%})")

    report['label'] = {
        'positive_count': pos_count,
        'negative_count': neg_count,
        'positive_rate': pos_rate,
    }

    # ---- User/Item int features ----
    for group_name, group_key in [
        ('user_int', 'user_int'),
        ('item_int', 'item_int'),
    ]:
        features = schema[group_key]
        logging.info(f"\n=== {group_name} features ({len(features)}) ===")
        group_report = []
        for fid, vs, dim in features:
            col_name = f'{group_key}_feats_{fid}'
            ci = col_idx.get(col_name)
            if ci is None:
                continue

            feat_report = {'fid': fid, 'vocab_size': vs, 'dim': dim}

            if dim == 1:
                # Scalar feature
                vals = batch.column(ci).to_pylist()
                valid = [v for v in vals if v is not None and v > 0]
                missing = sum(1 for v in vals if v is None or v <= 0)
                unique = len(set(valid))
                feat_report['type'] = 'scalar'
                feat_report['missing_rate'] = missing / B if B > 0 else 0
                feat_report['unique_values'] = unique
                feat_report['effective_ratio'] = unique / vs if vs > 0 else 0

                # WoE for low-cardinality features
                if unique <= 50 and valid:
                    val_counter = Counter(valid)
                    top_values = val_counter.most_common(20)
                    feat_report['top_values'] = [
                        {'value': v, 'count': c, 'ratio': c / len(valid)}
                        for v, c in top_values
                    ]
                    # WoE per value
                    pos_by_val = defaultdict(int)
                    neg_by_val = defaultdict(int)
                    for v, lb in zip(vals, labels):
                        if v is not None and v > 0:
                            if lb == 1:
                                pos_by_val[v] += 1
                            else:
                                neg_by_val[v] += 1
                    pos_counts = [pos_by_val.get(v, 0) for v, _ in top_values]
                    neg_counts = [neg_by_val.get(v, 0) for v, _ in top_values]
                    _, iv = compute_woe_iv(pos_counts, neg_counts, pos_count, neg_count)
                    feat_report['iv'] = iv

            else:
                # Multi-value feature
                raw_vals = batch.column(ci).to_pylist()
                lengths = []
                for v in raw_vals:
                    if isinstance(v, list):
                        lengths.append(len(v))
                    elif v is not None:
                        arr = to_list(v) if hasattr(v, 'as_py') else v
                        lengths.append(len(arr) if arr else 0)
                    else:
                        lengths.append(0)
                missing = sum(1 for l in lengths if l == 0)
                avg_len = safe_mean(lengths)
                feat_report['type'] = 'multivalue'
                feat_report['missing_rate'] = missing / B if B > 0 else 0
                feat_report['avg_length'] = avg_len
                feat_report['max_length'] = max(lengths)

            group_report.append(feat_report)

        report[group_name] = group_report

        # Summary
        scalars = [f for f in group_report if f['type'] == 'scalar']
        mvals = [f for f in group_report if f['type'] == 'multivalue']
        logging.info(f"  Scalars: {len(scalars)}, Multi-value: {len(mvals)}")
        if scalars:
            iv_feats = sorted(
                [f for f in scalars if 'iv' in f],
                key=lambda x: x['iv'], reverse=True)
            if iv_feats:
                logging.info(f"  Top-5 IV features:")
                for f in iv_feats[:5]:
                    logging.info(f"    fid={f['fid']}: IV={f['iv']:.4f}, "
                                 f"unique={f['unique_values']}")
        if mvals:
            avg_len = safe_mean([f['avg_length'] for f in mvals])
            logging.info(f"  Avg multi-value length: {avg_len:.1f}")

    # ---- User dense features ----
    user_dense = schema.get('user_dense', [])
    if user_dense:
        logging.info(f"\n=== user_dense features ({len(user_dense)}) ===")
        dense_report = []
        for fid, dim in user_dense:
            col_name = f'user_dense_feats_{fid}'
            ci = col_idx.get(col_name)
            if ci is None:
                continue
            raw_vals = batch.column(ci).to_pylist()
            # Flatten all values
            all_vals = []
            lengths = []
            for v in raw_vals:
                arr = to_list(v)
                if arr:
                    all_vals.extend(arr)
                    lengths.append(len(arr))
                else:
                    lengths.append(0)
            non_zero = [x for x in all_vals if x != 0]
            missing = sum(1 for l in lengths if l == 0)
            fr = {
                'fid': fid,
                'dim': dim,
                'missing_rate': missing / B if B > 0 else 0,
                'avg_length': safe_mean(lengths),
                'non_zero_ratio': len(non_zero) / len(all_vals) if all_vals else 0,
            }
            if non_zero:
                sorted_vals = sorted(non_zero)
                fr['mean'] = safe_mean(non_zero)
                fr['min'] = sorted_vals[0]
                fr['max'] = sorted_vals[-1]
                fr['p25'] = sorted_vals[len(sorted_vals) // 4]
                fr['p50'] = sorted_vals[len(sorted_vals) // 2]
                fr['p75'] = sorted_vals[3 * len(sorted_vals) // 4]
            dense_report.append(fr)
        report['user_dense'] = dense_report

    # ---- Sequence features ----
    seq_cfg = schema.get('seq', {})
    logging.info(f"\n=== Sequence domains ({len(seq_cfg)}) ===")
    seq_report = {}
    for domain, cfg in sorted(seq_cfg.items()):
        prefix = cfg['prefix']
        features = cfg['features']
        n_feats = len(features)
        # Get sequence lengths from the first sideinfo column
        first_fid = features[0][0]
        col_name = f'{prefix}_{first_fid}'
        ci = col_idx.get(col_name)
        if ci is None:
            continue

        raw_vals = batch.column(ci).to_pylist()
        lengths = [len(to_list(v)) if to_list(v) else 0 for v in raw_vals]
        avg_len = safe_mean(lengths)
        non_empty = sum(1 for l in lengths if l > 0)

        sr = {
            'domain': domain,
            'prefix': prefix,
            'num_features': n_feats,
            'non_empty_rate': non_empty / B if B > 0 else 0,
            'avg_length': avg_len,
            'max_length': max(lengths),
            'p50_length': sorted(lengths)[len(lengths) // 2],
            'p90_length': sorted(lengths)[9 * len(lengths) // 10],
            'p95_length': sorted(lengths)[19 * len(lengths) // 20],
            'p99_length': sorted(lengths)[99 * len(lengths) // 100],
        }
        # Feature-level stats per sequence domain
        feat_stats = []
        for fid, vs in features:
            col_name_i = f'{prefix}_{fid}'
            cidx = col_idx.get(col_name_i)
            if cidx is None:
                continue
            vals_raw = batch.column(cidx).to_pylist()
            all_vals = []
            for v in vals_raw:
                arr = to_list(v)
                if arr:
                    all_vals.extend(arr)
            if all_vals:
                unique = len(set(all_vals))
                feat_stats.append({
                    'fid': fid,
                    'vocab_size': vs,
                    'unique_values': unique,
                    'effective_ratio': unique / vs if vs > 0 else 0,
                })
        sr['feature_stats'] = feat_stats

        seq_report[domain] = sr

        logging.info(f"  {domain}: {n_feats} features, "
                     f"non_empty={non_empty / B:.2%}, "
                     f"avg_len={avg_len:.1f}, p50={sr['p50_length']}, "
                     f"p90={sr['p90_length']}, p99={sr['p99_length']}")

    report['sequences'] = seq_report

    return report


def main():
    parser = argparse.ArgumentParser(
        description='Analyze parquet data for feature engineering')
    parser.add_argument('--parquet', type=str, default=None,
                        help='Path to a single parquet file')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Data directory containing *.parquet files')
    parser.add_argument('--schema', type=str, required=True,
                        help='Path to schema.json')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON path for full report')
    parser.add_argument('--max_rows', type=int, default=50000,
                        help='Max rows to sample for analysis')
    args = parser.parse_args()

    # Determine parquet path
    if args.parquet:
        parquet_path = args.parquet
    elif args.data_dir:
        import glob
        files = sorted(glob.glob(os.path.join(args.data_dir, '*.parquet')))
        if not files:
            raise FileNotFoundError(f"No .parquet files in {args.data_dir}")
        parquet_path = files[0]
        logging.info(f"Using first parquet file: {parquet_path}")
    else:
        raise ValueError("Either --parquet or --data_dir must be provided")

    report = analyze_parquet(parquet_path, args.schema, args.max_rows)

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        logging.info(f"\nFull report saved to {args.output}")


if __name__ == '__main__':
    main()
