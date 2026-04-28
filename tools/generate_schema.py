"""Generate schema.json from a demo parquet file (no numpy dependency)."""
import argparse
import json
import re
import pyarrow.parquet as pq


def parse_feature_name(col_name):
    m = re.search(r'_(\d+)$', col_name)
    return int(m.group(1)) if m else None


def is_list_type(arrow_type):
    return str(arrow_type).startswith('list')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('parquet', help='Path to demo parquet file')
    parser.add_argument('-o', '--output', default='schema.json', help='Output path')
    args = parser.parse_args()

    pf = pq.ParquetFile(args.parquet)
    names = pf.schema_arrow.names
    types = [pf.schema_arrow.field(i).type for i in range(len(names))]
    batch = pf.read_row_group(0)
    B = batch.num_rows

    user_int_cols = []
    item_int_cols = []
    user_dense_cols = []
    seq_cols_by_domain = {}

    for idx, name in enumerate(names):
        fid = parse_feature_name(name)
        if fid is None:
            continue

        is_list = is_list_type(types[idx])
        col = batch.column(idx)

        # Group seq columns
        for dp in ['domain_a_seq', 'domain_b_seq', 'domain_c_seq', 'domain_d_seq']:
            if name.startswith(dp + '_'):
                seq_cols_by_domain.setdefault(dp, []).append((fid, idx))
                break

        if name.startswith('user_int_feats_'):
            if is_list:
                lengths = [len(col[i].as_py() or []) for i in range(min(100, B))]
                dim = max(max(lengths), 1)
            else:
                dim = 1
            vals = []
            for i in range(min(500, B)):
                v = col[i].as_py()
                if is_list and v:
                    vals.extend(v)
                elif not is_list and v is not None:
                    vals.append(v)
            vs = max(max(vals) + 1, 2) if vals else 2
            user_int_cols.append((fid, vs, dim))

        elif name.startswith('item_int_feats_'):
            if is_list:
                lengths = [len(col[i].as_py() or []) for i in range(min(100, B))]
                dim = max(max(lengths), 1)
            else:
                dim = 1
            vals = []
            for i in range(min(500, B)):
                v = col[i].as_py()
                if is_list and v:
                    vals.extend(v)
                elif not is_list and v is not None:
                    vals.append(v)
            vs = max(max(vals) + 1, 2) if vals else 2
            item_int_cols.append((fid, vs, dim))

        elif name.startswith('user_dense_feats_'):
            lengths = [len(col[i].as_py() or []) for i in range(min(100, B))]
            dim = max(max(lengths), 1)
            user_dense_cols.append((fid, dim))

    user_int_cols.sort(key=lambda x: x[0])
    item_int_cols.sort(key=lambda x: x[0])
    user_dense_cols.sort(key=lambda x: x[0])

    domain_map = {
        'domain_a_seq': 'seq_a', 'domain_b_seq': 'seq_b',
        'domain_c_seq': 'seq_c', 'domain_d_seq': 'seq_d',
    }
    seq_cfg = {}
    for prefix, cols in sorted(seq_cols_by_domain.items()):
        domain = domain_map[prefix]
        cols.sort(key=lambda x: x[0])
        features = []
        for fid, idx in cols:
            all_vals = []
            for i in range(min(500, B)):
                v = batch.column(idx)[i].as_py()
                if v:
                    all_vals.extend(v)
            vs = max(max(all_vals) + 1, 2) if all_vals else 2
            features.append([fid, vs])
        seq_cfg[domain] = {'prefix': prefix, 'ts_fid': None, 'features': features}

    schema = {
        'user_int': [[fid, vs, dim] for fid, vs, dim in user_int_cols],
        'item_int': [[fid, vs, dim] for fid, vs, dim in item_int_cols],
        'user_dense': [[fid, dim] for fid, dim in user_dense_cols],
        'item_dense': [],
        'seq': seq_cfg,
    }

    with open(args.output, 'w') as f:
        json.dump(schema, f, indent=2)

    for k, v in schema.items():
        if k == 'seq':
            print(f"  {k}:")
            for d, cfg in v.items():
                print(f"    {d}: {len(cfg['features'])} features, prefix={cfg['prefix']}")
        elif isinstance(v, list):
            print(f"  {k}: {len(v)} features")


if __name__ == '__main__':
    main()
