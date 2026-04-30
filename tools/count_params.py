#!/usr/bin/env python
"""模型参数量统计 - 按组件分解, 基于实际 schema 和超参数."""

import os, sys, json
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)

# --- 超参数 (对齐 run.sh 当前值) ---
D_MODEL = 96
EMB_DIM = 64
NUM_QUERIES = 2
NUM_BLOCKS = 3
NUM_HEADS = 4
HIDDEN_MULT = 4
USER_NS_TOKENS = 5
ITEM_NS_TOKENS = 2
EMB_SKIP_THRESHOLD = 1_000_000
SEQ_ID_THRESHOLD = 50000
NUM_TIME_BUCKETS = 65
RANK_MIXER_MODE = 'full'
USE_ROPE = False

# --- 加载 schema ---
schema_path = os.path.join(PROJECT_DIR, 'data', 'schema.json')
with open(schema_path) as f:
    schema = json.load(f)

# --- 统计 embedding 表 ---
def count_int_embeddings(features, prefix=""):
    """返回 [(名称, 参数量), ...]"""
    rows = []
    for fid, vs, dim in features:
        skip = vs <= 0 or (EMB_SKIP_THRESHOLD > 0 and vs > EMB_SKIP_THRESHOLD)
        if skip:
            rows.append((f"{prefix}fid={fid}(skip)", 0))
        else:
            n = (vs + 1) * EMB_DIM
            rows.append((f"{prefix}fid={fid}(v={vs})", n))
    return rows

print("=" * 70)
print(f"  模型参数量分解")
print(f"  d_model={D_MODEL}, emb_dim={EMB_DIM}, blocks={NUM_BLOCKS}")
print(f"  heads={NUM_HEADS}, queries={NUM_QUERIES}, emb_skip>{EMB_SKIP_THRESHOLD}")
print("=" * 70)

# ---- 1. 静态离散特征 Embedding ----
user_int_rows = count_int_embeddings(schema['user_int'], "user_int.")
item_int_rows = count_int_embeddings(schema['item_int'], "item_int.")

print("\n--- 1. 静态 Embedding 表 ---")
user_int_total = sum(r[1] for r in user_int_rows)
item_int_total = sum(r[1] for r in item_int_rows)
user_skipped = sum(1 for r in user_int_rows if r[1] == 0)
item_skipped = sum(1 for r in item_int_rows if r[1] == 0)
print(f"  user_int: {len(user_int_rows)} 个特征, "
      f"跳过 {user_skipped}, 有效 {len(user_int_rows)-user_skipped}")
print(f"    总参数: {user_int_total:,}")
print(f"  item_int: {len(item_int_rows)} 个特征, "
      f"跳过 {item_skipped}, 有效 {len(item_int_rows)-item_skipped}")
print(f"    总参数: {item_int_total:,}")

# ---- 2. 序列 Embedding ----
seq_total = 0
seq_details = {}
for domain in sorted(schema['seq']):
    cfg = schema['seq'][domain]
    all_fids = [f[0] for f in cfg['features']]
    ts_fid = cfg['ts_fid']
    sideinfo = [f for f in all_fids if f != ts_fid]
    total = 0
    for fid, vs in cfg['features']:
        if fid == ts_fid:
            continue
        skip = vs <= 0 or (EMB_SKIP_THRESHOLD > 0 and vs > EMB_SKIP_THRESHOLD)
        if not skip:
            total += (vs + 1) * EMB_DIM
    seq_details[domain] = {
        'total_features': len(cfg['features']),
        'sideinfo': len(sideinfo),
        'skipped': sum(1 for f, vs in cfg['features'] if f != ts_fid and (vs <= 0 or (EMB_SKIP_THRESHOLD > 0 and vs > EMB_SKIP_THRESHOLD))),
        'params': total,
    }
    seq_total += total

print(f"\n--- 2. 序列 Embedding 表 ---")
for d, info in seq_details.items():
    print(f"  {d}: {info['sideinfo']} 个特征, 跳过 {info['skipped']}, "
          f"有效 {info['sideinfo']-info['skipped']}, "
          f"参数: {info['params']:,}")
print(f"  序列 Embedding 总计: {seq_total:,}")

# ---- 3. 时间桶 Embedding ----
time_emb_params = NUM_TIME_BUCKETS * D_MODEL if NUM_TIME_BUCKETS > 0 else 0
print(f"\n--- 3. 时间桶 Embedding ---")
print(f"  {NUM_TIME_BUCKETS} buckets × {D_MODEL} = {time_emb_params:,}")

# ---- 4. NS Tokenizer 投影层 ----
# RankMixerNSTokenizer:
# 每个 NS token 有一个投影: Linear(chunk_dim, d_model) + LayerNorm(d_model)
# chunk_dim = ceil(total_emb_dim / num_ns_tokens)
user_int_total_emb_dim = (len(user_int_rows) - user_skipped) * EMB_DIM
item_int_total_emb_dim = (len(item_int_rows) - item_skipped) * EMB_DIM

user_chunk_dim = -(-user_int_total_emb_dim // USER_NS_TOKENS)  # ceil div
item_chunk_dim = -(-item_int_total_emb_dim // ITEM_NS_TOKENS)

user_proj_params = USER_NS_TOKENS * (user_chunk_dim * D_MODEL + D_MODEL * 2)  # Linear + LN
item_proj_params = ITEM_NS_TOKENS * (item_chunk_dim * D_MODEL + D_MODEL * 2)

print(f"\n--- 4. NS Tokenizer 投影 ---")
print(f"  user_ns: {USER_NS_TOKENS} tokens, chunk_dim={user_chunk_dim}, "
      f"params={user_proj_params:,}")
print(f"  item_ns: {ITEM_NS_TOKENS} tokens, chunk_dim={item_chunk_dim}, "
      f"params={item_proj_params:,}")

# ---- 5. User Dense 投影 ----
user_dense_dim = sum(f[1] for f in schema['user_dense'])
user_dense_proj_params = user_dense_dim * D_MODEL + D_MODEL * 2  # Linear + LN
print(f"\n--- 5. User Dense 投影 ---")
print(f"  dim={user_dense_dim} → {D_MODEL}, params={user_dense_proj_params:,}")

# ---- 6. 序列投影 (每个域一个) ----
seq_proj_total = 0
for domain in sorted(schema['seq']):
    cfg = schema['seq'][domain]
    ts_fid = cfg['ts_fid']
    n_sideinfo = len([f for f, _ in cfg['features'] if f != ts_fid])
    n_skipped = sum(1 for f, vs in cfg['features'] if f != ts_fid and (vs <= 0 or (EMB_SKIP_THRESHOLD > 0 and vs > EMB_SKIP_THRESHOLD)))
    n_eff = n_sideinfo - n_skipped
    # For each domain: Linear(n_eff * emb_dim, d_model) + LayerNorm
    # But wait, the code uses len(vs) * emb_dim for all features, not just effective ones
    # Let me check the model code...
    # self._seq_proj[domain] = nn.Sequential(
    #     nn.Linear(len(vs) * emb_dim, d_model),
    #     nn.LayerNorm(d_model),
    # )
    # where vs = seq_vocab_sizes[domain], which is the full list of sideinfo features
    # So the input dim is always n_sideinfo * emb_dim, not n_eff * emb_dim
    # But the zero embeddings still produce zeros, so it's functionally equivalent
    inp = n_sideinfo * EMB_DIM
    p = inp * D_MODEL + D_MODEL + D_MODEL * 2  # Linear + bias + LN
    seq_proj_total += p
    print(f"  {domain}_proj: Linear({inp}, {D_MODEL}), params={p:,}")

print(f"  序列投影总计: {seq_proj_total:,}")

# ---- 7. Query Generator ----
# MultiSeqQueryGenerator:
# global_info_dim = (num_ns + 1) * d_model
num_ns = USER_NS_TOKENS + 1 + ITEM_NS_TOKENS  # +1 for user_dense
global_info_dim = (num_ns + 1) * D_MODEL
num_seq = len(schema['seq'])
# Each sequence has NUM_QUERIES FFNs:
# Linear(global_info_dim, d_model*hidden_mult) + Linear(d_model*hidden_mult, d_model) + LN
q_gen_ffn_params = (
    global_info_dim * D_MODEL * HIDDEN_MULT + D_MODEL * HIDDEN_MULT +  # first Linear
    D_MODEL * HIDDEN_MULT * D_MODEL + D_MODEL +  # second Linear
    D_MODEL * 2  # LN
)
q_gen_total = num_seq * NUM_QUERIES * q_gen_ffn_params
# Plus global_info_norm
q_gen_total += global_info_dim * 2
print(f"\n--- 7. Query Generator ---")
print(f"  global_info_dim={global_info_dim}, {NUM_QUERIES} queries × {num_seq} seqs")
print(f"  总参数: {q_gen_total:,}")

# ---- 8. HyFormer Blocks (每个) ----
# Each block has: S × SeqEncoder + S × CrossAttention + RankMixer

# SeqEncoder (Transformer):
# Self-Attention: QKV Linear(d_model, d_model*3) + Out Linear(d_model, d_model)
# SwiGLU FFN: Linear(d_model, d_model*hidden_mult) + Linear(d_model*hidden_mult, d_model)
# 2 × LayerNorm

sa_params = (
    D_MODEL * D_MODEL * 3 + D_MODEL * 3 +  # QKV
    D_MODEL * D_MODEL + D_MODEL +  # Out proj
    D_MODEL * 2 * 2  # 2 LN
)
swiglu_ffn_params = (
    D_MODEL * D_MODEL * HIDDEN_MULT + D_MODEL * HIDDEN_MULT +  # W1
    D_MODEL * D_MODEL * HIDDEN_MULT + D_MODEL * HIDDEN_MULT +  # W2
    D_MODEL * 2  # LN
)
seq_encoder_params = sa_params + swiglu_ffn_params

# CrossAttention:
# Q proj from Q tokens (q_tokens shape is [B, Nq, D], but cross attention
# takes Q as query with shape [B, Nq, D] and projects it)
# K, V from sequence tokens [B, L, D]
# So: Linear(D, D) for Q, Linear(D, D*2) for KV, Linear(D, D) for out
cross_attn_params = (
    D_MODEL * D_MODEL + D_MODEL +  # Q proj
    D_MODEL * D_MODEL * 2 + D_MODEL * 2 +  # KV proj
    D_MODEL * D_MODEL + D_MODEL +  # Out proj
    D_MODEL * 2 * 2  # 2 LN
)

# RankMixer (full mode):
# Per-token FFN: 2 × Linear(D, D*HIDDEN_MULT) + LN
T = NUM_QUERIES * num_seq + num_ns
rank_mixer_params = (
    D_MODEL * D_MODEL * HIDDEN_MULT + D_MODEL * HIDDEN_MULT +  # W1 (shared across T tokens)
    D_MODEL * HIDDEN_MULT * D_MODEL + D_MODEL +  # W2 (shared across T tokens)
    D_MODEL * 2  # LN
)

block_params = (num_seq * seq_encoder_params + num_seq * cross_attn_params + rank_mixer_params)
print(f"\n--- 8. HyFormer Block (×{NUM_BLOCKS}) ---")
print(f"  每块: {num_seq}×SeqEncoder + {num_seq}×CrossAttn + RankMixer")
print(f"    SeqEncoder (Transformer): {seq_encoder_params:,}")
print(f"    CrossAttention:           {cross_attn_params:,}")
print(f"    RankMixer (T={T}):        {rank_mixer_params:,}")
print(f"  每块参数: {block_params:,}")
print(f"  {NUM_BLOCKS} 块总计: {block_params * NUM_BLOCKS:,}")

# ---- 9. 输出头 ----
# output_proj: Linear(Nq * S * D, D) + LN
output_proj_params = (
    NUM_QUERIES * num_seq * D_MODEL * D_MODEL + D_MODEL +  # Linear
    D_MODEL * 2  # LN
)
# classifier: Linear(D, D) + LN + Linear(D, 1)
classifier_params = (
    D_MODEL * D_MODEL + D_MODEL +  # first Linear
    D_MODEL * 2 +  # LN
    D_MODEL * 1 + 1  # second Linear
)
print(f"\n--- 9. 输出头 ---")
print(f"  output_proj: {output_proj_params:,}")
print(f"  classifier:  {classifier_params:,}")

# ---- Plus RoPE (if enabled) ----
rope_params = 0
if USE_ROPE:
    # RotaryEmbedding has inv_freq buffer, negligible params
    pass

# ---- 汇总 ----
total_embed = user_int_total + item_int_total + seq_total + time_emb_params
total_ns = user_proj_params + item_proj_params + user_dense_proj_params
total_seq = seq_proj_total + q_gen_total + block_params * NUM_BLOCKS
total_head = output_proj_params + classifier_params
grand_total = total_embed + total_ns + total_seq + total_head

print(f"\n{'='*70}")
print(f"  参数汇总")
print(f"{'='*70}")
print(f"  {'组件':<40s} {'参数量':>15s} {'占比':>10s}")
print(f"  {'-'*60}")
print(f"  {'1. 静态离散 Embedding (user+item)':<40s} {user_int_total+item_int_total:>15,} {((user_int_total+item_int_total)/grand_total*100):>9.1f}%")
print(f"  {'2. 序列 Embedding':<40s} {seq_total:>15,} {((seq_total)/grand_total*100):>9.1f}%")
print(f"  {'3. 时间桶 Embedding':<40s} {time_emb_params:>15,} {((time_emb_params)/grand_total*100):>9.1f}%")
print(f"  {'4. NS Tokenizer 投影':<40s} {user_proj_params+item_proj_params:>15,} {((user_proj_params+item_proj_params)/grand_total*100):>9.1f}%")
print(f"  {'5. User Dense 投影':<40s} {user_dense_proj_params:>15,} {((user_dense_proj_params)/grand_total*100):>9.1f}%")
print(f"  {'6. 序列投影 + Query Gen':<40s} {seq_proj_total+q_gen_total:>15,} {((seq_proj_total+q_gen_total)/grand_total*100):>9.1f}%")
print(f"  {'7. HyFormer Blocks (×'+str(NUM_BLOCKS)+')':<40s} {block_params*NUM_BLOCKS:>15,} {((block_params*NUM_BLOCKS)/grand_total*100):>9.1f}%")
print(f"  {'8. 输出头':<40s} {output_proj_params+classifier_params:>15,} {((output_proj_params+classifier_params)/grand_total*100):>9.1f}%")
print(f"  {'-'*60}")
print(f"  {'总计':<40s} {grand_total:>15,} {100:>9.1f}%")
print(f"\n  Embedding 类 (1+2+3): {total_embed:>15,} ({total_embed/grand_total*100:.1f}%)")
print(f"  FFN / 投影类 (4+5+6+7+8): {total_ns+total_seq+total_head:>15,} ({(total_ns+total_seq+total_head)/grand_total*100:.1f}%)")
print(f"  其中 Adagrad 优化 (Embedding): {total_embed:>15,}")
print(f"  其中 AdamW 优化 (其余): {grand_total-total_embed:>15,}")
