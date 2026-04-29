#!/usr/bin/env python
"""Quick parameter distribution analysis."""

# Current config
d_model = 96
emb_dim = 64
num_blocks = 3
num_heads = 4
num_queries = 2
num_seqs = 4
num_ns = 8  # 5 user tokens + 1 user_dense + 2 item tokens
hidden_mult = 4

# ---- Embedding params by feature ----
# Sequence features kept at emb_skip_threshold=1M:
seq_emb_params = {
    'seq_a': {38: 47700000, 44: 815000, 45: 487000, 43: 214000,
              42: 64000, 46: 1200, 40: 1300, 41: 768},
    'seq_b': {74: 30500000, 88: 12800000, 76: 8500000, 79: 729000,
              72: 653000, 73: 433000, 78: 271000, 71: 171000,
              70: 47000, 77: 11000, 75: 2000, 68: 1900},
    'seq_c': {36: 62600000, 37: 604000, 31: 436000, 35: 185000,
              30: 54000, 28: 4700, 32: 512, 33: 384},
    'seq_d': {23: 38800000, 22: 25900000, 20: 690000, 21: 316000,
              19: 211000, 18: 62000, 24: 34000, 25: 1000, 17: 384},
}
user_item_emb = 3_500_000  # rough: ~60 low-vocab features
time_emb = 65 * 64

total_seq_emb = sum(sum(d.values()) for d in seq_emb_params.values())
total_emb = total_seq_emb + user_item_emb + time_emb

print('=== Embedding Parameter Distribution ===')
for domain in ['seq_a', 'seq_b', 'seq_c', 'seq_d']:
    s = sum(seq_emb_params[domain].values())
    print(f'  {domain}: {s/1e6:.1f}M ({s/total_emb*100:.1f}%)')
print(f'  user_int+item_int+time: {user_item_emb/1e6:.1f}M ({user_item_emb/total_emb*100:.1f}%)')
print(f'  TOTAL embedding: {total_emb/1e6:.1f}M')
print()

# Top features
all_seq = []
for domain, feats in seq_emb_params.items():
    for fid, params in feats.items():
        all_seq.append((domain, fid, params))
all_seq.sort(key=lambda x: -x[2])

print('=== Top-5 Single-Feature Embeddings ===')
cum = 0
for i, (dom, fid, params) in enumerate(all_seq[:5]):
    pct = params / total_emb * 100
    cum += pct
    print(f'  #{i+1} {dom} fid={fid}: {params/1e6:.1f}M ({pct:.1f}%)')
print(f'  Top-5 total: {cum:.1f}% of embedding params')
print(f'  Remaining {len(all_seq)-5} features: {sum(p for _,_,p in all_seq[5:])/1e6:.1f}M')
print()

# ---- Non-embedding params ----
ffn_hidden = d_model * hidden_mult  # 384

# NS Tokenizers
user_ns = 5 * (589 * d_model + d_model * 2)  # Linear(589,96) + LN
item_ns = 2 * (448 * d_model + d_model * 2)  # Linear(448,96) + LN
ns_total = user_ns + item_ns

# Seq projections: Linear(n_feats*emb_dim, d_model) + LN
seq_proj = sum((n * emb_dim * d_model + d_model * 2) for n in [8, 13, 11, 9])

# User dense
dense_proj = 688 * d_model + d_model * 2

# Query Generator
global_dim = (num_ns + 1) * d_model  # 864
qg_ln = global_dim * 2
per_ffn = (global_dim * ffn_hidden + ffn_hidden) + (ffn_hidden * d_model + d_model) + d_model * 2
qg_total = qg_ln + num_seqs * num_queries * per_ffn

# Per TransformerEncoder
enc = (2 * d_model * 2  # 2 LN
       + 5 * (d_model * d_model + d_model)  # W_q,k,v,o,g
       + (d_model * ffn_hidden + ffn_hidden) + (ffn_hidden * d_model + d_model))  # FFN

# Per CrossAttention
cross = (2 * d_model * 2  # 2 LN
         + 5 * (d_model * d_model + d_model))  # W_q,k,v,o,g

# RankMixerBlock
mixer = (2 * d_model * 2  # 2 LN
         + (d_model * ffn_hidden + ffn_hidden)  # fc1
         + (ffn_hidden * d_model + d_model))  # fc2

per_block = 4 * enc + 4 * cross + mixer
blocks_total = num_blocks * per_block

# Output + Classifier
output = (num_queries * num_seqs * d_model) * d_model + d_model * 2
classifier = (d_model * d_model + d_model) + d_model * 2 + (d_model + 1)

non_emb = ns_total + seq_proj + dense_proj + qg_total + blocks_total + output + classifier

print('=== Non-Embedding Parameter Distribution ===')
print(f'  NS Tokenizers:          {ns_total/1e3:.1f}K')
print(f'  Seq projections:        {seq_proj/1e3:.1f}K')
print(f'  User dense proj:        {dense_proj/1e3:.1f}K')
print(f'  Query Generator:        {qg_total/1e6:.2f}M ({qg_total/non_emb*100:.1f}%)')
print(f'  HyFormer blocks x3:     {blocks_total/1e6:.2f}M ({blocks_total/non_emb*100:.1f}%)')
print(f'  Output+Classifier:      {(output+classifier)/1e3:.1f}K')
print(f'  TOTAL non-embedding:    {non_emb/1e6:.2f}M')
print()

total = total_emb + non_emb
print('=== Overall ===')
print(f'  Embedding:       {total_emb/1e6:.1f}M ({total_emb/total*100:.1f}%)')
print(f'  Non-embedding:   {non_emb/1e6:.2f}M ({non_emb/total*100:.1f}%)')
print(f'  Total:           {total/1e6:.1f}M')
print()

# Memory estimate
emb_w = total_emb * 4 / 1e9
ada = total_emb * 4 / 1e9  # Adagrad
adam = non_emb * 4 * 2 / 1e9  # AdamW
print('=== GPU Memory (params + optimizers only) ===')
print(f'  Embed weights:    {emb_w:.2f} GB')
print(f'  Adagrad (emb):    {ada:.2f} GB')
print(f'  AdamW (dense):    {adam:.4f} GB')
print(f'  Subtotal:         {(emb_w+ada+adam):.2f} GB')
print(f'  (Activations, gradients, ctx NOT included)')
print()

# Dead embedding rows estimate
print('=== Dead Embedding Rows (never updated) ===')
dead_info = [
    ('seq_c fid=36', 977479, 46.5, 62600000),
    ('seq_a fid=38', 745286, 40.0, 47700000),
    ('seq_d fid=23', 606041, 76.9, 38800000),
    ('seq_b fid=74', 476333, 46.4, 30500000),
    ('seq_d fid=22', 404398, 49.6, 25900000),
]
total_dead_bytes = 0
for name, vocab, eff_pct, params in dead_info:
    dead = int(vocab * (1 - eff_pct/100))
    dead_bytes = dead * emb_dim * 4
    total_dead_bytes += dead_bytes
    print(f'  {name}: vocab={vocab:,}, eff={eff_pct}%, dead_rows≈{dead:,}, waste={dead_bytes/1e6:.0f}MB')
print(f'  Total dead weight (top-5 only): {total_dead_bytes/1e9:.2f} GB')

# Alternative thresholds
print()
print('=== Alternative emb_skip Thresholds ===')
# Features that would be additionally skipped at 500K
extra_500k = [
    ('seq_a fid=38', 745286, 47700000),
    ('seq_c fid=36', 977479, 62600000),
    ('seq_d fid=23', 606041, 38800000),
]
saved = sum(p for _, _, p in extra_500k)
print(f'  threshold=500K (vs current 1M):')
print(f'    Additional skipped: {len(extra_500k)} features')
for name, vocab, params in extra_500k:
    print(f'    - {name}: vocab={vocab:,}, saved={params/1e6:.1f}M params')
print(f'    Total saved: {saved/1e6:.1f}M params ({saved/total*100:.1f}% of total)')
print(f'    New total: {(total-saved)/1e6:.1f}M params ({100-total_emb*saved/total_emb/total*100:.1f}% reduction)')
print(f'    New non-emb/total ratio: {non_emb/(total-saved)*100:.1f}%')
