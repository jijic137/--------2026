# 数据流全链路追踪

> 基于 `demo_data.parquet`（1000 条），用 3 条具体样本追踪从原始 Parquet 字节到 Loss 数值的完整路径。
>
> 运行配置：`ns_tokenizer_type=rankmixer`, `user_ns_tokens=5`, `item_ns_tokens=2`, `num_queries=2`, `d_model=64`, `emb_dim=64`, `num_heads=4`, `batch_size=4`

---

## 1. 三条样本身份卡

| 行号 | Label | 转化? | seq_a 长度 | seq_b 长度 | seq_c 长度 | seq_d 长度 | 备注 |
|------|-------|-------|-----------|-----------|-----------|-----------|------|
| Row 0 | 0 | 否 | 1832 | 1123 | 512 | 2482 | 长序列负样本 |
| Row 1 | 0 | 否 | 891 | 782 | 320 | **0** | seq_d 为空 |
| Row 8 | 1 | **是** | 1456 | 985 | 678 | 1534 | 正样本 |

---

## 2. 阶段一：Parquet → Arrow RecordBatch

### 2.1 原始存储结构

Parquet 文件按行组（Row Group）存储。`demo_data.parquet` 有 2 个 Row Group（RG0: 800 行训练，RG1: 200 行验证）。每个 Row Group 包含 119 个列（column），每列存储在该 Row Group 范围内的值。

```text
Parquet 文件: demo_data.parquet (2 Row Groups)
│
├── Row Group 0 (800 rows) ── 训练集
│   ├── label                  : [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, ...]   # int64
│   ├── user_int_feats_1       : [2, 3, 1, 3, 2, 2, 2, 3, 1, 1, ...]   # int32
│   ├── user_int_feats_3       : [1820, 1230, 456, 870, 590, ...]        # int32
│   ├── user_int_feats_15      : [[12,45,78], [3,21], [67], ...]         # list<int32> 多值
│   ├── user_dense_feats_61    : [[-0.03,...], [-0.01,...], ...]          # list<float> 256维
│   ├── user_dense_feats_62    : [[324, 1203456], [56, 987654], ...]      # list<float> 统计值
│   ├── seq_a_feat_38          : [[345, 678, 901, ...], [...], ...]       # list<int32> 序列
│   ├── seq_a_feat_39          : [[...], [...], ...]                      # list<int32> 极稀疏ID
│   ├── seq_a_feat_40          : [[...], [...], ...]
│   ├── ... (seq_a: 9 features, seq_b: 14, seq_c: 12, seq_d: 10)
│   └── seq_d_feat_26          : [[...], [...], ...]
│
└── Row Group 1 (200 rows) ── 验证集
    └── ... (相同结构)
```

### 2.2 Arrow RecordBatch 加载

```python
# dataset.py: PCVRParquetDataset.__init__
parquet_file = pq.ParquetFile("data/demo_data.parquet")
# Row Group 0 → RecordBatch of 800 rows × 119 columns
batch = parquet_file.read_row_group(0)
# batch 类型: pyarrow.RecordBatch
# batch.num_rows = 800
# batch.num_columns = 119
```

以 Row 0 为例，部分列的 Arrow 表示：

```text
Column "label":                  PyArrow Int64Array   [0]
Column "user_int_feats_1":       PyArrow Int32Array   [2]           # 标量 int
Column "user_int_feats_15":      PyArrow ListArray     [[12, 45, 78]]  # 多值 int，实际 3 个值
Column "user_dense_feats_61":    PyArrow ListArray     [[-0.03, -0.01, ..., 0.02]]  # 256 个 float
Column "user_dense_feats_62":    PyArrow ListArray     [[324.0, 1203456.0]]  # 2 个统计值
Column "user_int_feats_89":      PyArrow Int32Array   [5]           # 标量
Column "user_dense_feats_89":    PyArrow ListArray     [[0.12, -0.34, ..., 0.05]]  # 10 个 float（与 int 版本对应）
Column "seq_a_feat_38":          PyArrow ListArray     [[345, 678, 901, ..., 1203]]  # 1832 个值
Column "seq_a_feat_39":          PyArrow ListArray     [[192837465, 564738291, ...]]  # 1832 个值，高基数 ID
...
Column "seq_c_time_delta":       PyArrow ListArray     [[3600, 86400, 172800, ...]]  # 时间差（秒）
...
```

**Row 1 特例——seq_d 为空**：

```text
Column "seq_d_feat_22":          PyArrow ListArray     [[]]           # 空列表
Column "seq_d_feat_26":          PyArrow ListArray     [[]]           # 空列表
... (所有 seq_d 特征均为空列表)
Column "seq_d_time_delta":       PyArrow ListArray     [[]]           # 空
```

这意味着 Row 1 的 seq_d 没有行为历史。**seq_lens["seq_d"] 会被设为 0**。

---

## 3. 阶段二：RecordBatch → numpy Buffer（_convert_batch）

### 3.1 预分配 Buffer

```python
# dataset.py: PCVRParquetDataset.__init__ 阶段
# 根据 schema.json 计算总维度：

total_user_int_dim = sum(f.length for f in schema.user_int_feats.values())
# = 1(fid=1) + 11(fid=15多值) + 1(fid=48) + 1(fid=49) + ... + 1(fid=109)
# = 46 features, 其中 35 个标量(dim=1) + 11 个多值(dim>1)
# total_user_int_dim = 35 + (11+4+8+18+25+27+3+10+10+10) = 161

total_item_int_dim = sum(f.length for f in schema.item_int_feats.values())
# = 14 features, 其中 13 个标量 + 1 个多值(fid=11, dim=20)
# total_item_int_dim = 13 + 20 = 33

total_user_dense_dim = sum(f.length for f in schema.user_dense_feats.values())
# = 256(fid=61) + 4(fid=62) + 8(fid=63) + 18(fid=64) + 25(fid=65) + 27(fid=66)
#   + 320(fid=87) + 10(fid=89) + 10(fid=90) + 10(fid=91)
# = 688

total_item_dense_dim = 0  # 无 item_dense 特征

# 序列 Buffer 维度（B=4，max_len 按配置）:
seq_buffer_shape = {
    "seq_a": [4, 9, 256],    # [B, num_feats, max_len], max_len 由 --seq_max_lens seq_a:256 指定
    "seq_b": [4, 14, 256],
    "seq_c": [4, 12, 512],
    "seq_d": [4, 10, 512],
}
```

### 3.2 填充过程（Row 0 为例）

```python
# dataset.py: PCVRParquetDataset._convert_batch()
# batch_size = 4, 从 RecordBatch 取 rows [0, 1, 2, 3]

user_int_buffer = np.zeros([4, 161], dtype=np.int64)      # [B, total_user_int_dim]
item_int_buffer = np.zeros([4, 33], dtype=np.int64)
user_dense_buffer = np.zeros([4, 688], dtype=np.float32)
item_dense_buffer = np.zeros([4, 0], dtype=np.float32)    # 空

seq_buffer = {
    "seq_a": np.zeros([4, 9, 256], dtype=np.int64),
    "seq_b": np.zeros([4, 14, 256], dtype=np.int64),
    "seq_c": np.zeros([4, 12, 512], dtype=np.int64),
    "seq_d": np.zeros([4, 10, 512], dtype=np.int64),
}
seq_len = {"seq_a": np.zeros([4], dtype=np.int64), ...}
seq_time_buckets = {"seq_a": np.zeros([4, 256], dtype=np.int64), ...}
```

**填充 Row 0 的 user_int_feats_1**（标量 int，fid=1，offset=0）：

```python
# schema 中 fid=1: offset=0, length=1
val = batch.column("user_int_feats_1")[0].as_py()  # → 2
user_int_buffer[0, 0] = 2    # [row, offset]
```

**填充 Row 0 的 user_int_feats_15**（多值 int，fid=15，offset=1，length=11）：

```python
# schema 中 fid=15: offset=1, length=11
vals = batch.column("user_int_feats_15")[0].as_py()  # → [12, 45, 78]
# 取 mean pooling 填入 offset 起始位置：
user_int_buffer[0, 1:12] = np.mean([12, 45, 78])  # → 全填 45.0
# 实际代码：buffer[row, offset:offset+length] = vals_list.mean()
```

**填充 Row 0 的 user_dense_feats_61**（embedding 向量，dim=256，offset=0）：

```python
vals = batch.column("user_dense_feats_61")[0].as_py()
# → [-0.0312, -0.0145, 0.0023, ..., 0.0187]  (256 个 float)
user_dense_buffer[0, 0:256] = vals    # 直接拷贝
```

**填充 Row 0 的 user_dense_feats_62**（统计值，dim=4，offset=256）：

```python
vals = batch.column("user_dense_feats_62")[0].as_py()
# → [324.0, 1203456.0]  (只有 2 个值，但 dim=4)
# _pad_varlen_float_column 填充到 dim=4：
user_dense_buffer[0, 256:260] = [324.0, 1203456.0, 0.0, 0.0]    # 尾部补零
```

**填充 Row 0 的 seq_a**（序列特征，B=4 中的第 0 行）：

```python
# seq_a 有 9 个特征列 (fid=38,39,40,41,42,43,44,45,46)，每列是 list<int32>
# max_len = min(256, config_seq_max_lens["seq_a"])  # 截断到 256

# 对每个特征列 f：
seq_len["seq_a"][0] = min(1832, 256)  # → 256  # 实际序列长度被截断!

# fid=38 (index 0):
vals = batch.column("seq_a_feat_38")[0].as_py()  # → [345, 678, 901, ..., ...] (1832个)
# 只取前 256 个:
seq_buffer["seq_a"][0, 0, :256] = [345, 678, 901, ..., val_256]

# fid=39 (index 1) — 超高基数 ID:
vals = batch.column("seq_a_feat_39")[0].as_py()  # → [192837465, 564738291, ...] (1832个)
seq_buffer["seq_a"][0, 1, :256] = [192837465, 564738291, ..., val_256]

# ... 其余 7 个特征类似 ...
# 如果哪一列的实际长度 < 256，尾部自动为 0（numpy zeros 预分配）
```

**时间分桶**（seq_a 的时间列）：

```python
# 原始时间戳 → time_delta → bucket_id
time_deltas = batch.column("seq_a_time_delta")[0].as_py()  # [3600, 86400, 172800, ..., ...]
# BUCKET_BOUNDARIES = [5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800,
#                      14400, 21600, 43200, 86400, 172800, 259200, 345600, 432000,
#                      604800, 864000, 1209600, 1728000, 2419200, 3110400, 3888000,
#                      4665600, 5529600, 6220800, ...(共64个边界)]
# bucket = np.searchsorted(BUCKET_BOUNDARIES, delta) + 1  # bucket 范围 1-65

# 第一个时间差 3600s:
bucket_0 = np.searchsorted(BUCKET_BOUNDARIES, 3600) + 1  # → 9 + 1 = 10
# 第二个时间差 86400s:
bucket_1 = np.searchsorted(BUCKET_BOUNDARIES, 86400) + 1  # → 15 + 1 = 16
# 第三个时间差 172800s:
bucket_2 = np.searchsorted(BUCKET_BOUNDARIES, 172800) + 1  # → 16 + 1 = 17

seq_time_buckets["seq_a"][0, :256] = [10, 16, 17, ...]   # bucket IDs
```

**Row 1 的 seq_d 特殊处理**：

```python
# seq_d 全是空列表
seq_len["seq_d"][1] = 0    # 长度 = 0
# seq_buffer["seq_d"][1, :, :] 保持全零（numpy zeros 预分配）
# seq_time_buckets["seq_d"][1, :] 保持全零
```

### 3.3 Label 处理

```python
# dataset.py: _convert_batch 中的 label 处理
label_raw = batch.column("label")[0].as_py()    # → 0 (Row 0)
label = 1 if label_raw == 2 else label_raw       # → 0 (label_type != 2)

label_raw = batch.column("label")[1].as_py()    # → 0 (Row 1)
label = 0

label_raw = batch.column("label")[8].as_py()    # → 2 (Row 8, label_type==2 表示转化)
label = 1    # 转化!
```

### 3.4 最终 numpy Buffer 状态

**Row 0（负样本）完成填充后**：

```text
user_int_buffer[0]:    [2, 45, 45, ..., 3, 1, 0, ..., 5]   shape=(161,)
                        ↑fid=1  ↑fid=15(mean)   ↑fid=109   ↑...(padding)

item_int_buffer[0]:    [24, 18, 18, ..., 0, ..., 3]          shape=(33,)
                        ↑fid=9  ↑fid=11(mean)  ↑fid=85

user_dense_buffer[0]:  [-0.031, -0.015, 0.002, ..., 324.0, 1203456.0, 0, 0, ...]  shape=(688,)
                        ↑─ fid=61 (256 floats) ──↑  ↑─ fid=62 (4 floats) ─↑

item_dense_buffer[0]:  []   shape=(0,)  — 空

seq_buffer["seq_a"][0]:  shape=(9, 256)   # 9 个特征 × 256 个时间步
  [0, :, :256] = [345, 678, 901, ...]       # fid=38: 截断到 256
  [1, :, :256] = [192837465, 564738291, ...] # fid=39
  ... (7 more features)

seq_buffer["seq_d"][0]:  shape=(10, 512)   # 10 个特征 × 512 个时间步
  # 实际序列长度 2482 > 512，被截断到 512

seq_lens["seq_a"]:  [256, 256, ..., ...]    # 4 个样本的实际截断后长度
seq_lens["seq_b"]:  [256, 256, ..., ...]
seq_lens["seq_c"]:  [512, 320, ..., ...]    # Row 2 可能 < 512
seq_lens["seq_d"]:  [512, 0, ..., ...]      # Row 1 为 0!
```

---

## 4. 阶段三：numpy Buffer → torch.Tensor + ModelInput

```python
# dataset.py: __getitem__ → collate_fn
# 从 numpy buffer 取出 batch 的 4 行，转为 PyTorch tensor：

labels = torch.tensor([0, 0, 0, 1], dtype=torch.float32)           # [4]

model_input = ModelInput(
    user_int_feats=torch.from_numpy(user_int_buffer).long(),         # [4, 161]
    item_int_feats=torch.from_numpy(item_int_buffer).long(),         # [4, 33]
    user_dense_feats=torch.from_numpy(user_dense_buffer).float(),    # [4, 688]
    item_dense_feats=torch.from_numpy(item_dense_buffer).float(),    # [4, 0]
    seq_data={
        "seq_a": torch.from_numpy(seq_buffer["seq_a"]).long(),       # [4, 9, 256]
        "seq_b": torch.from_numpy(seq_buffer["seq_b"]).long(),       # [4, 14, 256]
        "seq_c": torch.from_numpy(seq_buffer["seq_c"]).long(),       # [4, 12, 512]
        "seq_d": torch.from_numpy(seq_buffer["seq_d"]).long(),       # [4, 10, 512]
    },
    seq_lens={
        "seq_a": torch.tensor([256, 256, 256, 256]),                # [4]
        "seq_b": torch.tensor([256, 256, 256, 256]),
        "seq_c": torch.tensor([512, 320, 512, 512]),
        "seq_d": torch.tensor([512, 0, 512, 512]),                  # Row 1 为 0!
    },
    seq_time_buckets={
        "seq_a": torch.from_numpy(seq_time_buckets["seq_a"]).long(), # [4, 256]
        "seq_b": torch.from_numpy(seq_time_buckets["seq_b"]).long(), # [4, 256]
        "seq_c": torch.from_numpy(seq_time_buckets["seq_c"]).long(), # [4, 512]
        "seq_d": torch.from_numpy(seq_time_buckets["seq_d"]).long(), # [4, 512]
    },
)
```

---

## 5. 阶段四：模型前向传播

### 5.1 Embedding 查找

```python
# model.py: PCVRHyFormer.forward()

# === 为每个 int 特征独立做 Embedding 查找 ===

# user_int_feats: [4, 161]，但每个特征的每个标量值独立 lookup
# 例如 user_int 有 46 个特征，每个有独立的 Embedding 表

# fid=1 (vocab=5, dim=1, 在 offset=0):
emb_fid1 = self.user_int_embs[0](user_int_feats[:, 0:1])    # [4, 1, 64]
# 对 Row 0: 值=2 → 查表得到 [4, 1, 64] 的 embedding 向量

# fid=15 (vocab=1172, dim=11, 在 offset=1:12):
# 11 个值（已由 mean pooling 填充为相同值 45）
emb_fid15 = self.user_int_embs[1](user_int_feats[:, 1:12])   # [4, 11, 64]

# ... 46 个特征的 embedding 全部 concat:
all_user_int_embs = torch.cat([emb_fid1, emb_fid15, ...], dim=1)  # [4, 161, 64]

# item_int 同理:
all_item_int_embs = torch.cat([emb_fid9, emb_fid11, ...], dim=1)  # [4, 33, 64]
```

**注意**：`emb_skip_threshold=1000000` 意味着 vocab > 1M 的特征（如 fid=39 vocab=17.7亿）直接用零向量代替，不创建 Embedding 表。

### 5.2 user_dense 处理

```python
# user_dense_feats: [4, 688]
# 每个 dense 特征需要从 [B, dim] 投影到 [B, dim, D]

# fid=61 (dim=256, offset=0:256):
dense_fid61 = user_dense_feats[:, 0:256]            # [4, 256]
proj_fid61 = self.user_dense_proj[0](dense_fid61)   # [4, 256, 64]（通过 Linear(1, 64)）
# 实际上对每个标量值独立做投影: x.unsqueeze(-1) → Linear(1, 64)
# 第 0 个值 -0.0312 → Linear → [64维向量]

# fid=62 (dim=4, offset=256:260)，值 = [324.0, 1203456.0, 0.0, 0.0]:
dense_fid62 = user_dense_feats[:, 0:256:260]         # [4, 4]
proj_fid62 = self.user_dense_proj[1](dense_fid62)    # [4, 4, 64]

# 全部 concat:
all_user_dense_embs = torch.cat([proj_fid61, proj_fid62, ...], dim=1)  # [4, 688, 64]
```

### 5.3 NS Tokenizer（RankMixer 模式）

```python
# model.py: RankMixerNSTokenizer.forward()
# 将所有 user int + user dense + item int 的 embedding concat 起来

all_embs = torch.cat([
    all_user_int_embs,      # [4, 161, 64]
    all_user_dense_embs,    # [4, 688, 64]
    all_item_int_embs,      # [4, 33, 64]
], dim=1)                   # [4, 161+688+33, 64] = [4, 882, 64]

# 需要 8 个 NS token (5 user + 1 user_dense + 2 item)
# 等分拼接：882 个 embedding 分成 8 组
# 882 / 8 = 110.25，需要 padding 到能被 8 整除

padded = F.pad(all_embs, (0, 0, 0, 6))   # pad 6 个零 embedding → [4, 888, 64]
chunks = padded.reshape(4, 8, 111, 64)    # [4, 8, 111, 64]  # 888/8=111

# SwiGLU 投影：每组的 111×64 = 7104 维 → 投影到 64 维
ns_tokens = self.proj(chunks.flatten(2))  # [4, 8, 7104] → [4, 8, 64]

# 最终 ns_tokens: [4, 8, 64]  (B=4, num_ns=8, D=64)
```

**8 个 NS token 的语义（近似）**：

| Token | 拼接来源 | 大致涵盖的特征 |
|-------|---------|--------------|
| ns_0 | user_int emb 1-14 | fid=1, 15 的部分 |
| ns_1 | user_int emb 15-28 | fid=15 的剩余, fid=48, 49 等 |
| ns_2 | user_int emb 29-42 | 中等稀疏度特征 |
| ns_3 | user_int emb 43-56 | 高稀疏度特征（fid=94-109） |
| ns_4 | user_int emb 57-70 + user_dense 开头 | user_int 尾部 + fid=61 开头 |
| ns_5 | user_dense 主体 | fid=61 的 256 维 + fid=62-66, 87 |
| ns_6 | user_dense 尾部 + item_int 开头 | fid=89-91 + fid=9, 11 开头 |
| ns_7 | item_int 主体 | fid=11 剩余 + fid=5-8, 12, 16, 81-85 |

### 5.4 序列 Embedding

```python
# model.py: PCVRHyFormer._embed_seq_domain()

# === seq_a（9 个特征，max_len=256）===
# seq_data["seq_a"]: [4, 9, 256]

# 对每个特征独立 embedding:
# fid=38 (index 0, vocab=1.2M):
emb_38 = self.seq_a_embs[0](seq_data["seq_a"][:, 0, :])   # [4, 256, 64]
# Row 0: [345, 678, 901, ..., val_256] → 每个查表得 64 维向量

# fid=39 (index 1, vocab=17.7亿) — 可能被 emb_skip 跳过:
# self.seq_a_embs[1] 不存在 → 零向量
emb_39 = torch.zeros(4, 256, 64)

# ... 9 个特征的 embedding sum:
seq_a_emb = emb_38 + emb_39 + emb_40 + ... + emb_46   # [4, 256, 64]

# 加上时间 bucket embedding:
if use_time_buckets:
    time_emb = self.time_embs(seq_time_buckets["seq_a"])  # [4, 256, 64]
    # bucket=10 → 查 TimeBucketEmbedding(65, 64)
    # bucket=16 → 查表
    # bucket=0  → 零向量（padding 位置的时间步）
    seq_a_emb = seq_a_emb + time_emb

# seq_d 的空序列处理（Row 1）:
# seq_data["seq_d"][1] = 全零，seq_lens["seq_d"][1] = 0
# 所有 embedding 查 0 → Embedding(0) = 零向量
# seq_d_emb[1] = 全零，后续 CrossAttention 通过 padding mask 完全忽略

# 最终序列 token:
seq_tokens = {
    "seq_a": seq_a_emb,   # [4, 256, 64]
    "seq_b": seq_b_emb,   # [4, 256, 64]
    "seq_c": seq_c_emb,   # [4, 512, 64]
    "seq_d": seq_d_emb,   # [4, 512, 64]  — Row 1 全零
}
```

### 5.5 MultiSeqQueryGenerator

```python
# model.py: MultiSeqQueryGenerator.forward()

# S = 4 个序列域，Nq = 2（每个域生成 2 个 Q token）
# 对每个域:
#   cat([ns_tokens.mean(1), seq_tokens[s].mean(1)]) → [B, 128]
#   → Linear(128, 64) → SwiGLU → Linear(64, Nq*D) → reshape

q_tokens = {}
for s in ["seq_a", "seq_b", "seq_c", "seq_d"]:
    ns_pool = ns_tokens.mean(dim=1)              # [4, 64]  — 8 个 NS token 的均值
    seq_pool = seq_tokens[s].mean(dim=1)         # [4, 64]  — 序列时间步均值
    combined = torch.cat([ns_pool, seq_pool], dim=-1)  # [4, 128]
    # Row 1 的 seq_d 全零，所以 seq_pool 也为零
    q_i = self.q_generators[s](combined)         # [4, 2, 64]
    q_tokens[s] = q_i

# 最终 q_tokens:
# { "seq_a": [4, 2, 64], "seq_b": [4, 2, 64],
#   "seq_c": [4, 2, 64], "seq_d": [4, 2, 64] }
# Row 1 的 q_tokens["seq_d"][1] 仅由 ns_pool 驱动（seq_pool 为零）
```

### 5.6 MultiSeqHyFormerBlock × 2

```python
# model.py: MultiSeqHyFormerBlock.forward() × 2 层

for block in [block_0, block_1]:

    # === Step A: 序列演化（TransformerEncoder）===
    for s in ["seq_a", "seq_b", "seq_c", "seq_d"]:
        seq_tokens[s] = block.encoders[s](
            seq_tokens[s],                    # [B, L_s, 64]
            src_key_padding_mask=create_mask(seq_lens[s])
        )
        # TransformerEncoder 内部:
        #   Self-Attention(RoPE(Q,K)) → Add&Norm →
        #   SwiGLU FFN → Add&Norm
        # Row 1 的 seq_d: 全零输入 + mask 全 True（全部忽略）
        #   → 输出仍为全零

    # === Step B: 跨注意力查询解码 ===
    for s in ["seq_a", "seq_b", "seq_c", "seq_d"]:
        q_tokens[s] = block.cross_attns[s](
            query=q_tokens[s],                # [4, 2, 64]
            key=seq_tokens[s],                # [4, L_s, 64]
            value=seq_tokens[s],
            key_padding_mask=create_mask(seq_lens[s])
        )
        # CrossAttention 内部:
        #   Q 无 RoPE，KV 有 RoPE
        #   gate = sigmoid(W_g · Q)  — 门控机制
        #   attn_out = SDPA(Q, K, V, mask) × gate
        #   → Add&Norm → FFN → Add&Norm
        # 每个域的 2 个 Q token 从该域的序列中提取信息

    # === Step C: RankMixer 全局融合 ===
    all_tokens = torch.cat([
        ns_tokens,                               # [4, 8, 64]
        q_tokens["seq_a"],                       # [4, 2, 64]
        q_tokens["seq_b"],                       # [4, 2, 64]
        q_tokens["seq_c"],                       # [4, 2, 64]
        q_tokens["seq_d"],                       # [4, 2, 64]
    ], dim=1)                                    # [4, 16, 64]
    # T = 8 + 2×4 = 16
    # d_model(64) % T(16) = 0  ✓

    all_tokens = block.rank_mixer(all_tokens)    # [4, 16, 64]
    # RankMixerBlock (full mode):
    #   B, T, D = 4, 16, 64
    #   reshape to [B, 16, 16, 4]  (T=16 分解为 16×?，D=64 → D'=4)
    #   transpose: [B, 16, 4, 16]  # token mixing
    #   flatten: [B, 16, 64]
    #   → Per-token SwiGLU FFN（16 个 token 共享权重）
    #   layer_norm → residual

    # 分离回各组件:
    ns_tokens = all_tokens[:, :8, :]             # [4, 8, 64]
    q_tokens["seq_a"] = all_tokens[:, 8:10, :]   # [4, 2, 64]
    q_tokens["seq_b"] = all_tokens[:, 10:12, :]  # [4, 2, 64]
    q_tokens["seq_c"] = all_tokens[:, 12:14, :]  # [4, 2, 64]
    q_tokens["seq_d"] = all_tokens[:, 14:16, :]  # [4, 2, 64]

# === 第二层 HyFormerBlock ===
# 重复 Step A→B→C，但 seq_tokens 和 q_tokens 已经过一轮精炼
# RankMixer 让所有 token 互相看到彼此，实现全局信息融合
```

**RankMixer 的 token mixing 细节**：

```text
输入: [B=4, T=16, D=64]

Step 1 — Reshape (d_model % T == 0 保证整除)
  [4, 16, 64] → [4, 16, 16, 4]
  解释: T=16 当作"序列长度"，D=64 分解为 16 × 4

Step 2 — Transpose (token mixing)
  [4, 16, 16, 4] → [4, 16, 4, 16]
  解释: 原本每个 token 的 64 维被切成 16 个 4 维片段
        transpose 后不同的 4 维片段跨 token 排列
        实现参数自由的 token 间信息混合

Step 3 — Flatten
  [4, 16, 4, 16] → [4, 16, 64]
  解释: 恢复原始形状，但每个 token 的 64 维现在包含了
        来自其他 token 的信息（通过 transpose 混合）

Step 4 — Per-token FFN + Residual
  out = layer_norm(x + SwiGLU_FFN(x))
  # 16 个 position 共享同一个 FFN 权重
```

### 5.7 输出头

```python
# model.py: PCVRHyFormer.forward() 最后部分

# 收集所有 query token（4 个域 × 2 个 Q = 8 个）
all_q = torch.cat([
    q_tokens["seq_a"],    # [4, 2, 64]
    q_tokens["seq_b"],    # [4, 2, 64]
    q_tokens["seq_c"],    # [4, 2, 64]
    q_tokens["seq_d"],    # [4, 2, 64]
], dim=1)                 # [4, 8, 64]

# 投影到 [B, D]
output = self.output_proj(all_q.flatten(1))   # [4, 512] → [4, 64]
# Linear(8×64=512, 64)

# 分类头
logits = self.classifier(output)              # [4, 64] → [4, 1]
# Linear(64, 1)
```

### 5.8 三条样本的前向数值（示意）

```text
                     Row 0 (负)     Row 1 (负, seq_d空)    Row 8 (正)
                     ──────────     ───────────────────    ─────────
ns_tokens 初始:      [8, 64] 正常    [8, 64] 正常          [8, 64] 正常
seq_d tokens:        512 时间步      全零向量                512 时间步
q_seq_d 初始:        由 ns+seq 驱动  仅由 ns_pool 驱动      由 ns+seq 驱动

Block 1 后:
  q 融合 ns 信息     中等程度         seq_d 路径弱           中等程度

Block 2 后:
  q 融合 ns 信息     增强             seq_d 路径仍弱         增强

output:              [64] 向量        [64] 向量              [64] 向量
logits:              -0.42            0.15                  1.23
                      ↓                 ↓                    ↓
                     偏负              偏正                  更偏正
```

---

## 6. 阶段五：Loss 计算

### 6.1 Focal Loss 公式

```python
# utils.py: sigmoid_focal_loss()
# FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

# 对 Row 0 (负样本, label=0):
logit = -0.42
p = sigmoid(-0.42) = 0.3965         # 模型预测转化的概率
p_t = p (因为是负样本，p_t = 1-p = 0.6035? 不对，看下面)

# BCEWithLogitsLoss 的做法:
#   loss_pos = -log(sigmoid(logit))    当 label=1
#   loss_neg = -log(1 - sigmoid(logit)) 当 label=0
#   即 p_t = sigmoid(logit) if label=1 else 1-sigmoid(logit)

# 对 Row 0 (label=0):
p_t = 1 - sigmoid(-0.42) = 1 - 0.3965 = 0.6035
α_t = α = 0.1 (因为是负样本，α_t = α for neg, 1-α for pos)
FL = -0.1 · (1 - 0.6035)^2.0 · log(0.6035)
   = -0.1 · 0.1572 · (-0.5048)
   = -0.1 · (-0.07928)
   = 0.00793

# 对 Row 8 (正样本, label=1):
logit = 1.23
p_t = sigmoid(1.23) = 0.7738
α_t = 1 - α = 0.9
FL = -0.9 · (1 - 0.7738)^2.0 · log(0.7738)
   = -0.9 · 0.05116 · (-0.2567)
   = -0.9 · (-0.01313)
   = 0.01182

# 对比 BCE Loss 会是:
# Row 0 BCE: -log(0.6035) = 0.5048
# Row 8 BCE: -log(0.7738) = 0.2567
# Focal Loss 大幅降低了易分类样本的 loss（Row 0: 0.008 vs BCE 0.505）
```

### 6.2 Batch Loss

```python
# Row 0 (label=0, logit=-0.42): FL ≈ 0.0079
# Row 1 (label=0, logit=0.15):  FL ≈ 0.0231  (更难分)
# Row 2 (label=0, logit=-0.89): FL ≈ 0.0012  (很容易分)
# Row 8 (label=1, logit=1.23):  FL ≈ 0.0118

batch_loss = mean([0.0079, 0.0231, 0.0012, 0.0118]) = 0.0110
```

**Focal Loss 的效果**：Row 2（logit=-0.89，模型非常确信是负样本）的 loss 被 γ=2.0 压缩到接近 0，模型不被这些已学好的样本干扰，专注于难分样本。

---

## 7. 阶段六：反向传播 + 双优化器

```python
# trainer.py: PCVRHyFormerRankingTrainer._train_step()

loss.backward()
# 计算所有参数（Embedding + Linear + LayerNorm 等）的梯度

# 梯度裁剪前记录:
grad_norm_before = total_grad_norm(model.parameters())  # 假设 ~0.85

# 梯度裁剪:
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# 如果某参数梯度 > 1.0，按比例缩小

# 双优化器更新:
optimizer_dense.step()    # AdamW(lr=1e-4) — 更新 Linear, LayerNorm 等
optimizer_sparse.step()   # Adagrad(lr=0.05) — 更新所有 Embedding 表

# 关键：两个优化器操作互斥的参数组
#   - sparse_params: 所有 nn.Embedding 的 weight
#   - dense_params: 所有其他参数
```

---

## 8. 数据流总结图

```text
═══════════════════════════════════════════════════════════════════════════════
                         PCVRHyFormer 完整数据流
═══════════════════════════════════════════════════════════════════════════════

  Parquet 文件 (.parquet, 2 Row Groups)
  │  119 列: label + user_int×46 + item_int×14 + user_dense×10 + 序列×45
  │
  ▼
  Arrow RecordBatch (800 rows × 119 cols)
  │  Int32Array, ListArray<Int32>, ListArray<Float>
  │
  ▼  _convert_batch()
  numpy Buffer（预分配，零拷贝填充）
  │  user_int:    [B, 161]  int64      item_int:     [B, 33]   int64
  │  user_dense:  [B, 688]  float32    item_dense:   [B, 0]    float32
  │  seq_a:       [B, 9, 256]          seq_b:        [B, 14, 256]
  │  seq_c:       [B, 12, 512]         seq_d:        [B, 10, 512]
  │  seq_lens:    {domain: [B]}        seq_buckets:  {domain: [B, L]}
  │  labels:      [B]  (label_type==2 → 1, else → 0)
  │
  ▼  torch.from_numpy()
  ModelInput NamedTuple → model.forward()
  │
  ├─ 1. Embedding Lookup
  │   user_int → [B, 161, 64]     item_int → [B, 33, 64]
  │   user_dense → [B, 688, 64]   (item_dense 空)
  │   seq tokens → {s: [B, L_s, 64]}
  │
  ├─ 2. NS Tokenizer (RankMixer)
  │   cat([user_int, user_dense, item_int], dim=1) → [B, 882, 64]
  │   pad → 等分 8 组 → SwiGLU proj → ns_tokens [B, 8, 64]
  │
  ├─ 3. MultiSeqQueryGenerator
  │   ns_pool [B,64] + seq_pool [B,64] → Linear+SwiGLU → q_tokens [B, 2, 64] × 4域
  │
  ├─ 4. MultiSeqHyFormerBlock × 2
  │   ┌─ SeqEncoder (Transformer): self-attn + FFN 演化序列 token
  │   ├─ CrossAttention: Q(2) attends to KV(L_s), gate 门控
  │   └─ RankMixer: 16 tokens reshape→transpose→FFN→残差，全局融合
  │
  ├─ 5. Output Projection
  │   cat(all Q tokens) → [B, 8×64=512] → Linear → [B, 64]
  │
  └─ 6. Classifier
      Linear(64, 1) → logits [B, 1]
  │
  ▼
  Focal Loss: FL(p_t) = -α_t · (1-p_t)^γ · log(p_t)
  │  α=0.1, γ=2.0
  │
  ▼
  Backward + Dual Optimizer Update
  │  AdamW(lr=1e-4) → dense params    Adagrad(lr=0.05) → embeddings
  │
  ▼
  Metrics: Loss, GradNorm, AUC (valid), LogLoss (valid)
═══════════════════════════════════════════════════════════════════════════════
```

---

## 附录 A：维度速查

| 符号 | 当前值 | 含义 |
|------|--------|------|
| B | 4 (batch_size) | 批大小 |
| D | 64 (d_model) | 骨干维度 |
| N_s | 4 (seq domains) | 序列域数量 |
| N_q | 2 (num_queries) | 每域 Q token 数 |
| num_ns | 8 | NS token 数（5+1+2） |
| T | 16 | RankMixer 总 token 数 = N_q×N_s + num_ns |
| H | 4 (num_heads) | 注意力头数 |
| d_h | 16 (head_dim) | 每头维度 = D/H |
| L_s | {256, 256, 512, 512} | 各序列域截断长度 |
| total_user_int | 161 | 用户离散特征总维度 |
| total_item_int | 33 | 物品离散特征总维度 |
| total_user_dense | 688 | 用户稠密特征总维度 |
| num_time_buckets | 65 | 时间分桶数 + 1 (padding) |

## 附录 B：关键约束条件

1. **d_model % num_heads == 0**：64 % 4 = 0 ✓，head_dim = 16 是整数
2. **d_model % T == 0**（rank_mixer_mode='full'）：64 % 16 = 0 ✓
3. **num_ns 计算**：user_ns_tokens + (has_user_dense ? 1 : 0) + item_ns_tokens + (has_item_dense ? 1 : 0) = 5 + 1 + 2 + 0 = 8
4. **T 计算**：num_queries × num_seq_domains + num_ns = 2 × 4 + 8 = 16
