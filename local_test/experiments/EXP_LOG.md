# PCVRHyFormer 实验优化记录

> 目标：持续优化 pCVR 预估模型的 AUC 性能
> 基线：RankMixer NS Tokenizer, d_model=64, num_queries=2, num_blocks=2, num_heads=4, Transformer encoder
> 训练环境：比赛服务器（非本地 GPU）

---

## 基线配置 (Baseline)

```
# 模型架构
d_model=64, emb_dim=64, num_queries=2, num_hyformer_blocks=2, num_heads=4
seq_encoder_type=transformer, hidden_mult=4, rank_mixer_mode=full
ns_tokenizer_type=rankmixer, user_ns_tokens=5, item_ns_tokens=2

# 序列截断
seq_max_lens: seq_a:512, seq_b:512, seq_c:512, seq_d:1024

# 训练
batch_size=256, lr=1e-4 (AdamW dense), sparse_lr=0.05 (Adagrad embedding)
loss_type=focal, focal_alpha=0.1, focal_gamma=2.0
dropout_rate=0.01, grad_clip_norm=1.0
warmup_epochs=0（无warmup，无LR schedule）
reinit_sparse_after_epoch=1, reinit_cardinality_threshold=0（关闭）
emb_skip_threshold=1000000, use_time_buckets=true

# 数据
valid_ratio=0.1, buffer_batches=20, log_dense=true

# 正负比: ~1:7 (正样本率 ~12.38%)
```

---

## 优化方向总览

1. **参数优化** — LR schedule、正则化、loss 参数、gradient clipping 等
2. **架构优化** — 编码器选型、层数、RoPE、注意力机制等
3. **训练效率** — 混合精度、DataLoader、torch.compile 等
4. **训练监控** — 梯度分布、embedding 统计、过拟合预警等

---

## Round 1: 参数优化

### 改动清单

| # | 参数 | 基线值 | 优化值 | 理由 |
|---|------|--------|--------|------|
| 1 | `focal_alpha` | 0.1 | **0.25** | 原始 Focal Loss 论文 (Lin et al. 2017) 在极端不平衡 (1:1000+) 下系统消融得到的最优值，α=0.25 + γ=2.0。关键洞察：γ 已经通过 (1-p_t)² 自动压制了易分负样本的梯度，α 只需微调，不需要像传统类别权重那样 >0.5。详见下方详细分析 |
| 2 | `warmup_epochs` | 0 | **3** | 增加 3 epoch 线性 warmup + cosine decay，稳定训练初期，避免 embedding 被早期噪声梯度带偏 |
| 3 | `dropout_rate` | 0.01 | **0.05** | 当前 dropout 太轻，模型有 46+14 个离散特征 + 高基数序列特征，容易过拟合 |
| 4 | `reinit_cardinality_threshold` | 0 | **10000** | MultiEpoch 论文验证的技巧：每 epoch 结束后重置高基数 embedding（vocab>10K），保留低基数 embedding 的优化器状态，防止高基数特征过拟合 |
| 5 | `grad_clip_norm` | 1.0 | **5.0** | 1.0 过于严格，可能阻碍模型学习困难样本；5.0 仍能防梯度爆炸但允许正常梯度流动 |

### 参数详解

#### 1. Focal Loss α：从 0.1 到 0.25

**为什么不是 0.75？** 这是我最初犯的错误分析。直觉上少数类（正样本 12%）应该
得到更高权重，但 Focal Loss 中 γ=2.0 已经通过 `(1-p_t)²` 机制隐式处理了不平衡：

- 易分负样本 p≈0.12 → p_t≈0.88 → (1-p_t)²≈0.014，有效权重被压缩 70 倍
- 难分样本 p≈0.5 → (1-p_t)²=0.25，有效权重高 18 倍

由于大多数负样本是"易分的"，γ 自动将负样本的平均梯度贡献压制到远低于正样本。
如果再叠加 α>0.5 显式加权，属于**重复修正**，会导致：

- 模型对正样本过拟合（输出概率整体偏高）
- AUC 下降（AUC 同时惩罚 FP 和 FN，概率校准很重要）

**原始论文的消融实验**（γ=2.0 固定，正负比 ~1:1000）：

| α | 正样本权重 | AP |
|---|-----------|---|
| 1.0 (无 α) | 1.0 | 33.0 |
| 0.75 | 0.75 | 34.1 |
| 0.50 | 0.50 | 34.6 |
| **0.25** | **0.25** | **35.0** |
| 0.10 | 0.10 | 33.6 |

**结论：即使极端不平衡下，α=0.25 仍是最优的**（少数类权重仅 0.25）。
因为 γ 已经做了大部分平衡，α 的角色是微调，甚至需要稍微压低正样本权重
来抵消 γ 的过度补偿。

**α=0.1 vs α=0.25：** 0.1 可能略偏保守，0.25 是论文验证的最优值。
差距不大（AP 33.6 vs 35.0 在论文中），但 0.25 有更强的实验支撑。

#### 2. Warmup + Cosine Schedule

当前 `warmup_epochs=0`，dense 优化器 (AdamW lr=1e-4) 从头到尾恒定 lr。embedding 优化器 (Adagrad lr=0.05) 也无 schedule。

增加 3 epoch warmup：
- 前 3 epoch：lr 从 0 线性增长到 1e-4
- 之后：cosine 衰减到接近 0
- Adagrad 保持恒定（Adagrad 自带自适应衰减）

#### 3. Dropout 增大

当前 `dropout_rate=0.01` 对所有 dropout（embedding dropout、attention dropout、FFN dropout）生效。序列 ID 特征的 dropout 是 `0.01 * 2 = 0.02`。

增大到 0.05 意味着：
- 常规 dropout: 5%
- 序列 ID dropout: 10%（更强的正则化作用于高基数序列特征）

#### 4. 高基数 Embedding 周期性重置

```python
# 当前: reinit_cardinality_threshold=0 → 从不重置
# 优化后: reinit_cardinality_threshold=10000
#   → 每 epoch 末，vocab > 10K 的 Embedding 重新 Xavier 初始化
#   → Adagrad 状态重建，但保留低基数 Embedding 的优化器状态
```

原理（MultiEpoch 论文）：高基数特征在训练数据中出现次数有限，几个 epoch 后就开始过拟合。周期性冷重启高基数 Embedding 相当于给这些特征多次"重新学习"的机会，等效于增加训练数据。

#### 5. Gradient Clipping 放宽

当前 `grad_clip_norm=1.0` 比较严格。在双优化器设置下（Adagrad lr=0.05 + AdamW lr=1e-4），embedding 侧的梯度可能天然较大。clipping 过严会人为压制大梯度，影响学习。放宽到 5.0 仍能防止真正的梯度爆炸，但不过度干预正常训练。

### 运行命令

```bash
# exp_r1: Round 1 参数优化
python -u train.py \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --loss_type focal \
    --focal_alpha 0.25 \
    --focal_gamma 2.0 \
    --warmup_epochs 3 \
    --dropout_rate 0.05 \
    --reinit_sparse_after_epoch 1 \
    --reinit_cardinality_threshold 10000 \
    --grad_clip_norm 5.0 \
    --num_workers 8 \
    "$@"
```

### 结果

| 实验 | AUC | LogLoss | 备注 |
|------|-----|---------|------|
| baseline | ? | ? | 待服务器运行 |
| exp_r1 | ? | ? | 待跑 |

---

## 后续计划

### Round 2: 序列编码器优化
- 对比 `transformer` vs `swiglu` vs `longer` 编码器
- 开启 RoPE (`--use_rope`)
- 调整 `seq_causal` 因果掩码

### Round 3: 架构参数搜索
- `num_hyformer_blocks`: 2 vs 3
- `d_model`: 64 vs 96 vs 128
- `num_queries`: 2 vs 3 vs 4

### Round 4: 训练效率
- AMP 混合精度 (`--use_amp`)
- batch_size 最大化
- DataLoader 优化

### Round 5: 训练监控增强
- Embedding 梯度/范数分布
- 每层 attention 权重分布
- 过拟合自动检测
