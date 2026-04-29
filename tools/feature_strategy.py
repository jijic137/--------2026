#!/usr/bin/env python
"""Feature-level decision analysis: keep, skip, or special handling."""

# All "big" features (vocab > 300K kept at 1M, plus skipped ones)
features = [
    # (name, vocab, status_at_1M, eff_pct, sampled_avg_v, total_occurrences)
    ("seq_c fid=36", 977479, "kept", 46.5, 113.9, 51777741),
    ("seq_a fid=38", 745286, "kept", 40.0, 253.6, 75555517),
    ("seq_d fid=23", 606041, "kept", 76.9, 530.7, 247171178),
    ("seq_b fid=74", 476333, "kept", 46.4, 328.6, 72683077),
    ("seq_d fid=22", 404398, "kept", 49.6, 1233.5, 247171178),
    ("seq_c fid=34", 1031305, "skipped", 32.5, 154.5, 51777741),
    ("seq_c fid=29", 5764358, "skipped", 44.9, 20.0, 51777741),
    ("seq_b fid=69", 64710562, "skipped", 19.0, 5.9, 72683077),
    ("seq_c fid=47", 86335515, "skipped", 17.8, 3.4, 51777741),
]

EMB_DIM = 64
TOTAL_ROWS = 1010000

print("=" * 100)
print("  Feature Decision Matrix (sorted by estimated true avg/v)")
print("=" * 100)

# For each feature, compute estimated true avg/v using formula:
# true_avg_v = total_occurrences / vocab
# where total_occurrences = total_rows * domain_avg_seq_len * non_empty_pct
# We know the sampled total_vals per domain from the analysis output

# Actually, total_vals in the sample already gives us total_occurrences in sample
# Estimated total_occurrences in full data = total_vals_sample * (total_rows / sample_rows)
# But we also know the exact total_occurrences for the full sample
# From the data output, each domain's total_vals are full sample values

# The total_vals from the output are for ALL rows in the sample (100K)
# So per-row avg = total_vals / sample_rows
# Full data estimate = per-row avg * total_rows

SAMPLE_ROWS = 100625  # from server output

# Compute true avg/v estimates
results = []
for name, vocab, status, eff_pct, sampled_avg_v, total_vals_sample in features:
    # Estimated total occurrences in full dataset
    est_total = total_vals_sample * (TOTAL_ROWS / SAMPLE_ROWS)
    # True avg/v using schema vocab
    true_avg_v = est_total / vocab
    # Embedding params
    emb_params = (vocab + 1) * EMB_DIM
    emb_mb = emb_params * 4 / (1024**2)

    # Decision logic
    if true_avg_v < 2:
        decision = "MUST SKIP"
        reason = f"avg/v={true_avg_v:.1f}, 每个ID出现不到2次，学64维向量不可能"
    elif true_avg_v < 10:
        decision = "SKIP or HASH"
        reason = f"avg/v={true_avg_v:.1f}, 极稀疏，建议hash到小表(如K=10000)"
    elif true_avg_v < 50:
        decision = "LOW DIM"
        reason = f"avg/v={true_avg_v:.1f}, 稀疏，建议emb_dim=16或32"
    elif true_avg_v < 200:
        decision = "KEEP (monitor)"
        reason = f"avg/v={true_avg_v:.1f}, 临界，可保留但需监控过拟合"
    else:
        decision = "KEEP"
        reason = f"avg/v={true_avg_v:.1f}, 足够稠密"

    results.append((true_avg_v, name, vocab, status, eff_pct, sampled_avg_v,
                   true_avg_v, emb_mb, decision, reason))

results.sort(key=lambda x: x[0])

print(f"  {'Feature':<20s} {'vocab':>10s} {'1M状态':>8s} {'采样avg/v':>10s} {'真实avg/v':>10s} {'Emb大小':>8s} {'建议':>14s}")
print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*10} {'-'*10} {'-'*8} {'-'*14}")
for true_avg_v, name, vocab, status, eff_pct, sampled_avg_v, _, emb_mb, decision, reason in results:
    print(f"  {name:<20s} {vocab:>10,} {status:>8s} {sampled_avg_v:>10.1f} {true_avg_v:>10.1f} {emb_mb:>7.0f}M {decision:>14s}")

print()
print("  Key insight: '采样avg/v' 严重高估高基数特征的稀疏度(分母用了采样unique而非真实vocab)")
print("  '真实avg/v' = 全量预估出现次数 / schema精确vocab，更可靠")
print()

# Recommended thresholds
print("=" * 100)
print("  Recommended Feature Strategy")
print("=" * 100)
print()

# Strategy A: emb_skip at 1M (current), but hash the skipped ones
print("  Strategy A: emb_skip=1M + hash skipped features to K=10000")
print("  ─────────────────────────────────────────────────────────")
params_kept_1m = sum((v+1)*EMB_DIM for _, v, s, _, _, _ in features if s == "kept")
hash_params = 4 * 10000 * EMB_DIM  # 4 skipped features hashed to 10K each
print(f"    5 kept large features:  {params_kept_1m/1e6:.0f}M params")
print(f"    4 hashed features (K=10K each): {hash_params/1e6:.1f}M params")
print(f"    Total large feature params: {(params_kept_1m + hash_params)/1e6:.0f}M")
print(f"    Benefit: skipped features retain info via hashing (not zero vectors)")
print()

# Strategy B: emb_skip at 500K
print("  Strategy B: emb_skip=500K (skip vocabs > 500K)")
print("  ───────────────────────────────────────────────")
kept_at_500k = sum((v+1)*EMB_DIM for _, v, s, _, _, _ in features if s == "kept" and v <= 500000)
skipped_at_500k = sum((v+1)*EMB_DIM for _, v, s, _, _, _ in features if s == "kept" and v > 500000)
print(f"    Kept (<=500K):  {kept_at_500k/1e6:.0f}M params")
print(f"    Skipped (>500K): {skipped_at_500k/1e6:.0f}M params saved")
print(f"    Plus all originally skipped features still skipped")
print(f"    Benefit: saves ~149M params, non-emb ratio 2.5% -> 6.4%")
print()

# Strategy C: tiered emb_dim
print("  Strategy C: Tiered emb_dim (vocab-based)")
print("  ─────────────────────────────────────────")
tiers = [
    ("vocab > 1M",     0,     "skip (零向量)"),
    ("500K < v <= 1M", 16,    "emb_dim=16"),
    ("100K < v <= 500K", 32,  "emb_dim=32"),
    ("v <= 100K",      64,    "emb_dim=64 (全量)"),
]
total_tiered = 0
for desc, dim, note in tiers:
    if dim == 0:
        total_tiered += 0
        print(f"    {desc:<25s}: {note}")
    else:
        matching = [(n, v) for n, v, s, _, _, _ in features if s == "kept"]
        tier_params = 0
        for n, v in matching:
            if dim == 64 and v <= 100000:
                tier_params += (v+1)*dim
            elif dim == 32 and 100000 < v <= 500000:
                tier_params += (v+1)*dim
            elif dim == 16 and 500000 < v <= 1000000:
                tier_params += (v+1)*dim
        total_tiered += tier_params
        print(f"    {desc:<25s}: {tier_params/1e6:.0f}M params, {note}")
print(f"    (This requires code change to support per-feature emb_dim)")
print()

# seq_id_threshold analysis
print("=" * 100)
print("  seq_id_threshold Analysis")
print("=" * 100)
print(f"  Current: --seq_id_threshold 10000")
print(f"  Features with vocab > 10K get extra dropout (rate*2 = 0.02)")
print()
print(f"  Among ALL sequence features (41 total):")
# Count features above/below 10K
# From the data we have:
# seq_a: >10K: fid=38(745K),44(12.7K),45(7.6K-NO),43(3.3K-NO)...
# Let me just list them

seq_feats_all = {
    'seq_a': [(38,745286),(44,12735),(45,7612),(43,3342),(42,1005),(46,18),(40,19),(41,11)],
    'seq_b': [(69,64710562),(74,476333),(88,199678),(76,132080),(79,11387),(72,10203),
              (73,6761),(78,4229),(71,2669),(70,726),(77,166),(75,31),(68,28)],
    'seq_c': [(47,86335515),(29,5764358),(36,977479),(34,1031305),(37,9433),(31,6805),
              (35,2896),(30,846),(28,73),(32,7),(33,5)],
    'seq_d': [(23,606041),(22,404398),(20,10785),(21,4929),(19,3300),(18,966),(24,531),(25,15),(17,5)],
}

above_10k = 0
below_10k = 0
borderline = []
for domain, feats in seq_feats_all.items():
    for fid, vocab in feats:
        if vocab > 10000:
            above_10k += 1
            if vocab < 20000:
                borderline.append((domain, fid, vocab))
        else:
            below_10k += 1

print(f"    > 10K (get extra dropout): {above_10k} features")
print(f"    <= 10K (no extra dropout):  {below_10k} features")
print()
print(f"  Borderline features (10K < vocab < 20K, might not need extra dropout):")
for domain, fid, vocab in sorted(borderline, key=lambda x: x[2]):
    print(f"    {domain} fid={fid}: vocab={vocab:,}")

print()
print("  Recommendation: lower --seq_id_threshold to 20000 or 50000")
print("  Only truly high-cardinality ID features should get extra dropout")
