# PCVRHyFormer — 腾讯广告算法大赛 2026

> 点击后转化率（pCVR）预估模型，基于 Hybrid Transformer 架构。

---

## 项目简介

**任务**：给定用户-广告交互数据，预测用户点击广告后是否会完成转化行为（下载/购买/注册等）。这是一个**二分类问题**（转化/不转化），评估指标为 **AUC**。

**模型**：PCVRHyFormer 是一个多序列混合 Transformer 模型，核心设计：

- **NS Tokenizer**：将非序列特征（用户画像、广告属性）编码为 token 序列
- **MultiSeqHyFormerBlock**：对每个行为序列域独立进行序列演化和查询解码，再通过 RankMixer 全局融合
- **RoPE 位置编码**：可选的旋转位置编码，增强序列位置感知
- **Focal Loss**：应对正负样本严重不均衡（转化率通常 < 10%）

---

## 项目结构

```
├── model.py              # 模型定义（PCVRHyFormer + 所有子模块）
├── dataset.py            # 数据加载（Parquet → 训练 batch）
├── train.py              # 训练入口（CLI 参数、模型构建、训练启动）
├── trainer.py            # 训练循环（双优化器、梯度裁剪、早停、评估）
├── utils.py              # 工具函数（Focal Loss、EarlyStopping、日志、随机种子）
├── run.sh                # 比赛服务器入口
├── run_demo.sh           # 本地 Demo 训练（Git Bash）
├── run_demo.bat          # 本地 Demo 训练（CMD）
├── README.md             # 本文件
├── DATA_ANALYSIS.md      # 数据分析报告
├── .gitignore
├── config/
│   └── ns_groups.json    # NS 特征分组配置
└── tools/
    ├── generate_schema.py  # 从 Parquet 自动生成 schema.json
    └── analyze_data.py     # 数据统计分析脚本
```

---

## 数据流

```
Parquet 文件 (.parquet)
    │
    ▼
PCVRParquetDataset._convert_batch()
    ├── 预分配 numpy buffer（零拷贝优化）
    ├── int 特征：标量直接取值 / 多值列表 mean pooling
    ├── dense 特征：变长 float 列表 padding
    ├── 序列特征：3D buffer [B, num_feats, max_len] 填充
    ├── 时间分桶：timestamp → time_delta → bucket_id（可选）
    └── Label：label_type == 2 → 1, else 0
    │
    ▼
ModelInput NamedTuple
    ├── user_int_feats        [B, total_user_int_dim]
    ├── item_int_feats        [B, total_item_int_dim]
    ├── user_dense_feats      [B, total_user_dense_dim]
    ├── item_dense_feats      [B, 0]
    ├── seq_data              {domain: [B, num_feats, L]}
    ├── seq_lens              {domain: [B]}
    └── seq_time_buckets      {domain: [B, L]}
    │
    ▼
PCVRHyFormer.forward()
    1. NS Tokenizer → ns_tokens [B, num_ns, D]
    2. Seq Embedding → seq_tokens [B, L_i, D] × S
    3. MultiSeqQueryGenerator → q_tokens [B, Nq, D] × S
    4. MultiSeqHyFormerBlocks × N:
       a. SeqEncoder（序列演化）
       b. CrossAttention（查询解码）
       c. RankMixer（全局融合）
    5. Concat Q → Output Projection [B, D]
    6. Classifier → logits [B, 1]
```

---

## 模型架构

### 核心组件

| 模块 | 文件位置 | 功能 |
|------|---------|------|
| `RotaryEmbedding` | `model.py:26` | RoPE 预计算缓存 |
| `SwiGLU` | `model.py:100` | 门控激活 FFN |
| `RoPEMultiheadAttention` | `model.py:117` | 多头注意力 + RoPE |
| `CrossAttention` | `model.py:244` | 跨注意力（Q↔KV） |
| `RankMixerBlock` | `model.py:315` | Token Mixing + Per-token FFN |
| `MultiSeqQueryGenerator` | `model.py:415` | 多序列 Q token 生成 |
| `SwiGLUEncoder` | `model.py:502` | 纯 MLP 序列编码器 |
| `TransformerEncoder` | `model.py:544` | Self-Attention 序列编码器 |
| `LongerEncoder` | `model.py:616` | Top-K 压缩序列编码器 |
| `MultiSeqHyFormerBlock` | `model.py:850` | HyFormer 核心循环块 |
| `GroupNSTokenizer` | `model.py:988` | 基于分组的 NS token 化 |
| `RankMixerNSTokenizer` | `model.py:1070` | 基于等分拼接的 NS token 化 |
| `PCVRHyFormer` | `model.py:1192` | 主模型 |

### 维度约束

- `d_model % num_heads == 0`：head_dim 必须是整数
- `rank_mixer_mode='full'` 时需 `d_model % T == 0`，其中 `T = Nq × S + num_ns`
- `num_ns = user_ns_tokens + (has_user_dense) + item_ns_tokens + (has_item_dense)`

---

## 损失函数

| 类型 | CLI 参数 | 公式 | 适用场景 |
|------|---------|------|---------|
| BCE | `--loss_type bce` | `BCEWithLogitsLoss` | 均衡/微不均衡数据 |
| **Focal Loss**（默认） | `--loss_type focal` | `FL(p_t) = -α·(1-p_t)^γ·log(p_t)` | 正样本稀疏（α=0.1, γ=2.0） |

---

## 训练策略

### 双优化器

| 参数类型 | 优化器 | LR | 说明 |
|----------|--------|----|------|
| Embedding 表 | Adagrad | 0.05（可调） | 稀疏参数自适应学习率 |
| 其他参数 | AdamW | 1e-4（可调） | β=(0.9, 0.98) |

### 高基数特征冷重启（MultiEpoch 策略）

每 N 个 epoch 结束后，将 vocab > threshold 的 Embedding 重新 Xavier 初始化，保留低基数 Embedding 的优化状态。参考 [MultiEpoch: Reusing Training Data for CTR Prediction](https://arxiv.org/abs/2305.19531)。

### 特征过滤策略

| 参数 | 作用 |
|------|------|
| `emb_skip_threshold` | 构建时跳过 vocab 超过该值的 Embedding → 零向量替代 |
| `seq_id_threshold` | 序列中 vocab 超过该值的特征 → 施加额外 dropout（rate×2） |

---

## 快速开始

### 环境要求

```
Python >= 3.9
PyTorch >= 2.0（推荐 CUDA 12+）
pyarrow, scikit-learn, tensorboard
```

### 本地 Demo 训练

```bash
# Git Bash
bash run_demo.sh

# CMD
run_demo.bat
```

这会在 `data/demo_data.parquet`（1000条）上运行，自动生成 `schema.json` 并开始训练。

### 数据分析

```bash
python tools/analyze_data.py \
    --parquet data/demo_data.parquet \
    --schema data/schema.json \
    --output stats.json
```

查看 `DATA_ANALYSIS.md` 了解分析结果和特征工程建议。

### 生成 Schema

```bash
python tools/generate_schema.py your_data.parquet -o schema.json
```

### 完整训练

```bash
python -u train.py \
    --data_dir /path/to/data \
    --schema_path /path/to/schema.json \
    --ckpt_dir /path/to/ckpt \
    --log_dir /path/to/logs \
    --tf_events_dir /path/to/tf_events \
    --batch_size 256 \
    --num_epochs 999 \
    --patience 5 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --seq_encoder_type transformer \
    --loss_type focal \
    --use_rope
```

### 查看训练曲线

```bash
tensorboard --logdir tf_events
```

### 比赛服务器运行

```bash
bash run.sh
```

服务器通过环境变量提供路径：
- `TRAIN_DATA_PATH` — 训练数据目录（含 .parquet + schema.json）
- `TRAIN_CKPT_PATH` — checkpoint 输出目录
- `TRAIN_LOG_PATH` — 日志输出目录

---

## 关键参数速查

### 路径参数

| CLI | 环境变量 | 说明 |
|-----|---------|------|
| `--data_dir` | `TRAIN_DATA_PATH` | Parquet 数据目录 |
| `--schema_path` | — | schema.json 路径 |
| `--ckpt_dir` | `TRAIN_CKPT_PATH` | Checkpoint 输出 |
| `--log_dir` | `TRAIN_LOG_PATH` | 日志输出 |
| `--tf_events_dir` | `TRAIN_TF_EVENTS_PATH` | TensorBoard 事件 |

### 模型参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--d_model` | 64 | 骨干维度 |
| `--emb_dim` | 64 | 单 Embedding 维度 |
| `--num_queries` | 1 | 每序列 Q token 数 |
| `--num_hyformer_blocks` | 2 | HyFormer 块层数 |
| `--num_heads` | 4 | 注意力头数 |
| `--seq_encoder_type` | transformer | swiglu / transformer / longer |
| `--hidden_mult` | 4 | FFN 扩展倍数 |
| `--dropout_rate` | 0.01 | Dropout 率 |
| `--use_rope` | False | 启用 RoPE |

### 序列参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--seq_max_lens` | `seq_a:256,seq_b:256,seq_c:512,seq_d:512` | 每域截断长度 |
| `--seq_top_k` | 50 | LongerEncoder 压缩长度 |
| `--seq_causal` | False | LongerEncoder 因果掩码 |

### 训练参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--lr` | 1e-4 | 稠密参数学习率 |
| `--sparse_lr` | 0.05 | 稀疏参数学习率 |
| `--batch_size` | 256 | 批大小 |
| `--patience` | 5 | 早停容忍 epoch 数 |
| `--loss_type` | bce | bce / focal |

### 特征控制

| 参数 | 默认 | 说明 |
|------|------|------|
| `--emb_skip_threshold` | 0 | 跳过超大 vocab Embedding |
| `--seq_id_threshold` | 10000 | 序列 ID 特征判定阈值 |
| `--ns_tokenizer_type` | rankmixer | group / rankmixer |
| `--user_ns_tokens` | 0 | 用户 NS token 数（0=自动） |
| `--item_ns_tokens` | 0 | 物品 NS token 数（0=自动） |
| `--use_time_buckets` | True | 时间分桶嵌入 |

---

## 打点监控（TensorBoard）

| 指标 | 频率 | 说明 |
|------|------|------|
| `Loss/train` | 每步 | 训练损失 |
| `GradNorm/train` | 每步 | 梯度范数（裁剪前） |
| `Loss/train_epoch` | 每epoch | 训练损失 epoch 均值 |
| `GradNorm/train_epoch` | 每epoch | 梯度范数 epoch 均值 |
| `LR/dense` | 每epoch | 稠密参数学习率 |
| `LR/sparse` | 每epoch | 稀疏参数学习率 |
| `AUC/valid` | 每epoch | 验证集 AUC |
| `LogLoss/valid` | 每epoch | 验证集对数损失 |
| `Params/grad_norm_total` | 每5 epochs | 全体参数梯度范数 |
| `Params/grad_norm_embeddings` | 每5 epochs | Embedding 梯度范数 |
| `GPU/memory_*` | 每5 epochs | GPU 显存占用 |
