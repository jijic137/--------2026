#!/usr/bin/env python
"""GPU memory & compute impact of large embedding features."""

# Current top-5 features (vocab, kept at 1M threshold)
features = [
    ("seq_c fid=36", 977479, "kept"),
    ("seq_a fid=38", 745286, "kept"),
    ("seq_d fid=23", 606041, "kept"),
    ("seq_b fid=74", 476333, "kept"),
    ("seq_d fid=22", 404398, "kept"),
    # Skipped at 1M
    ("seq_b fid=69", 64710562, "skipped"),
    ("seq_c fid=47", 86335515, "skipped"),
    ("seq_c fid=29", 5764358, "skipped"),
    ("seq_c fid=34", 1031305, "skipped"),
]
EMB_DIM = 64
DTYPE = 4  # float32

print("=" * 85)
print("  Per-Feature GPU Memory Breakdown (float32, emb_dim=64)")
print("=" * 85)
print(f"  {'Feature':<20s} {'vocab':>10s} {'Emb params':>10s} {'Weight':>8s} {'Adagrad':>8s} {'Gradient':>8s} {'Total':>8s} {'Status':>8s}")
print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

total_weight = 0
total_adagrad = 0
total_grad = 0
for name, vocab, status in features:
    params = (vocab + 1) * EMB_DIM
    weight_mb = params * DTYPE / (1024**2)
    adagrad_mb = params * DTYPE / (1024**2)  # accumulator
    grad_mb = params * DTYPE / (1024**2)      # during backward
    total_mb = weight_mb + adagrad_mb + grad_mb
    if status == "kept":
        total_weight += weight_mb
        total_adagrad += adagrad_mb
        total_grad += grad_mb
    print(f"  {name:<20s} {vocab:>10,} {params:>10,} {weight_mb:>7.0f}M {adagrad_mb:>7.0f}M {grad_mb:>7.0f}M {total_mb:>7.0f}M {status:>8s}")

print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
kept_total = (total_weight + total_adagrad + total_grad)
print(f"  {'5 kept features':<20s} {'':>10s} {'':>10s} {total_weight:>7.0f}M {total_adagrad:>7.0f}M {total_grad:>7.0f}M {kept_total:>7.0f}M")
print()

# Rest of embedding params
other_emb_params = 236.8e6 - sum((v+1)*EMB_DIM for _, v, _ in features if v < 1e6)
# Actually let me compute from the known total
kept_emb_params = sum((v+1)*EMB_DIM for _, v, s in features if s == "kept")
other_params = 236.8e6 - kept_emb_params
other_weight = other_params * DTYPE / (1024**2)
other_adagrad = other_params * DTYPE / (1024**2)
other_grad = other_params * DTYPE / (1024**2)
other_total = other_weight + other_adagrad + other_grad
print(f"  {'Other ~32 seq + 60 ui':<20s} {'':>10s} {other_params:>10,.0f} {other_weight:>7.0f}M {other_adagrad:>7.0f}M {other_grad:>7.0f}M {other_total:>7.0f}M")

# Non-embedding
non_emb = 5.97e6
adam_m = non_emb * DTYPE / (1024**2)
adam_v = non_emb * DTYPE / (1024**2)
non_weight = non_emb * DTYPE / (1024**2)
non_grad = non_emb * DTYPE / (1024**2)
non_total = non_weight + non_grad + adam_m + adam_v
print(f"  {'Non-embedding (6M)':<20s} {'':>10s} {non_emb:>10,.0f} {non_weight:>7.0f}M {adam_m+adam_v:>7.0f}M {non_grad:>7.0f}M {non_total:>7.0f}M")

total_static = total_weight + total_adagrad + other_weight + other_adagrad + non_weight + adam_m + adam_v
total_peak = total_static + total_grad + other_grad + non_grad
print(f"\n  Static memory (persistent):   {total_static/1024:.2f} GB")
print(f"  Peak memory (+gradients):     {total_peak/1024:.2f} GB")

# Activations estimate
print(f"\n{'='*85}")
print(f"  Activation Memory Estimate")
print(f"{'='*85}")
B = 1024
L = {'seq_a': 256, 'seq_b': 256, 'seq_c': 256, 'seq_d': 512}
D = 96
H = 4

print(f"  batch_size={B}, d_model={D}, heads={H}")
print(f"  seq_max_lens: {L}")
print()

# Seq tokens: each domain [B, L, D]
seq_act = 0
for domain, max_l in L.items():
    tok = B * max_l * D * DTYPE
    # Self-attention: QK^T [B, H, L, L]
    attn = B * H * max_l * max_l * DTYPE
    seq_act += tok + attn
    print(f"  {domain} (L={max_l}): tokens={tok/1e6:.1f}MB, attn={attn/1e6:.1f}MB")

# Q tokens: 4 domains * 2 queries * [B, D]
q_tok = 4 * 2 * B * D * DTYPE
# NS tokens: [B, 8, D]
ns_tok = B * 8 * D * DTYPE
# Embedding lookup cache: [B, total_int_dim, emb_dim]
user_int = B * 161 * 64 * DTYPE
item_int = B * 33 * 64 * DTYPE
emb_cache = user_int + item_int

print(f"  Q+NS tokens: {(q_tok+ns_tok)/1e6:.1f}MB")
print(f"  Embed lookup cache: {emb_cache/1e6:.1f}MB")
print()

act_total = (seq_act + q_tok + ns_tok + emb_cache) * 2  # forward + backward
print(f"  Activation total (fw+bw, rough): {act_total/1e9:.2f} GB")

# If we used longer seq_lens
print(f"\n  --- If seq_max_lens changed to recommended ---")
L2 = {'seq_a': 2048, 'seq_b': 2048, 'seq_c': 1024, 'seq_d': 4096}
seq_act2 = 0
for domain, max_l in L2.items():
    tok = B * max_l * D * DTYPE
    attn = B * H * max_l * max_l * DTYPE
    seq_act2 += tok + attn
    print(f"  {domain} (L={max_l}): tokens={tok/1e6:.1f}MB, attn={(attn/1e9):.2f}GB")
act_total2 = (seq_act2 + q_tok + ns_tok + emb_cache) * 2
print(f"  Activation total (fw+bw, rough): {act_total2/1e9:.2f} GB")

# Parameter update cost
print(f"\n{'='*85}")
print(f"  Training Step Time Breakdown (conceptual)")
print(f"{'='*85}")
print(f"  Forward pass:")
print(f"    - NS tokenizer (60 emb lookups, mean pool, concat):  fast, memory-bound")
print(f"    - Seq embedding (37 emb lookups, concat, project):  medium, memory-bound")
print(f"    - HyFormer blocks (attention, FFN, cross-attn):    compute-bound")
print(f"    - Classifier:                                        negligible")
print(f"  Backward pass:")
print(f"    - Dense params (6M):   AdamW update, fast")
print(f"    - Sparse params (237M): Adagrad update per accessed row")
print(f"      * For high-vocab features: each unique ID in batch -> 1 row update")
print(f"      * For low-vocab features: most rows updated every batch")
print(f"  Bottleneck: embedding lookups are memory-bandwidth-bound")
print(f"              (155M lookups/batch x 256 bytes = ~40 GB read)")
