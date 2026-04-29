#!/usr/bin/env python
"""训练曲线绘图工具 - 从 TensorBoard 事件文件读取数据并生成中文图表.

用法:
    python tools/plot_training.py                          # 默认读取 tf_events/
    python tools/plot_training.py --smooth 0               # 不做平滑
    python tools/plot_training.py --output my_plot.png     # 指定输出文件
"""

import argparse
import os
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_DIR))


def find_event_files(logdir: str) -> list:
    """扫描日志目录, 找到所有 TensorBoard 事件文件."""
    logdir = Path(logdir)
    files = sorted(logdir.rglob("events.out.tfevents.*"))
    if not files:
        files = sorted(Path(".").glob("events.out.tfevents.*"))
    return [str(f) for f in files]


def read_all_scalars(event_paths: list) -> dict:
    """从事件文件读取所有标量数据, 返回 {标签: [(步数, 值), ...]}."""
    from tensorboard.backend.event_processing.event_accumulator \
        import EventAccumulator

    scalars: dict[str, list] = defaultdict(list)
    for path in event_paths:
        acc = EventAccumulator(path)
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            for event in acc.Scalars(tag):
                scalars[tag].append((event.step, event.value))
    for tag in scalars:
        scalars[tag].sort(key=lambda x: x[0])
    return scalars


def smooth(values: np.ndarray, factor: float = 0.6) -> np.ndarray:
    """指数移动平均平滑."""
    if factor <= 0 or len(values) < 3:
        return values
    s = np.zeros_like(values)
    last = values[0]
    for i in range(len(values)):
        last = last * factor + values[i] * (1 - factor)
        s[i] = last / (1 - factor ** (i + 1))
    return s


def plot(scalars: dict, output: str, smooth_factor: float = 0.6):
    """绘制训练曲线图."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 设置中文字体
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 四张子图: 损失 | 验证指标 | 梯度 | 学习率
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ---- 图1: 训练损失 ----
    ax = axes[0, 0]
    for tag, label, c in [
        ("Loss/train", "每步训练损失", "#4ecdc4"),
        ("Loss/train_epoch", "每epoch平均损失", "#ff6b6b"),
    ]:
        if tag in scalars:
            s = np.array([x[0] for x in scalars[tag]])
            v = np.array([x[1] for x in scalars[tag]])
            ax.plot(s, v, alpha=0.2, color=c, linewidth=0.5)
            ax.plot(s, smooth(v, smooth_factor), color=c, linewidth=2, label=label)
    ax.set_title("训练损失", fontsize=14, fontweight="bold")
    ax.set_xlabel("步数 / Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(True, alpha=0.3)

    # ---- 图2: 验证指标 ----
    ax = axes[0, 1]
    for tag, label, c in [
        ("AUC/valid", "验证集 AUC", "#1f77b4"),
        ("LogLoss/valid", "验证集 LogLoss", "#ff7f0e"),
    ]:
        if tag in scalars:
            s = np.array([x[0] for x in scalars[tag]])
            v = np.array([x[1] for x in scalars[tag]])
            ax.plot(s, v, color=c, linewidth=2, marker="o", markersize=4, label=label)
    ax.set_title("验证集指标", fontsize=14, fontweight="bold")
    ax.set_xlabel("全局步数"); ax.set_ylabel("值")
    ax.legend(); ax.grid(True, alpha=0.3)

    # ---- 图3: 梯度范数 ----
    ax = axes[1, 0]
    for tag, label, c in [
        ("GradNorm/train", "每步梯度范数", "#9467bd"),
        ("GradNorm/train_epoch", "每epoch平均梯度范数", "#2ca02c"),
    ]:
        if tag in scalars:
            s = np.array([x[0] for x in scalars[tag]])
            v = np.array([x[1] for x in scalars[tag]])
            ax.plot(s, v, alpha=0.2, color=c, linewidth=0.5)
            ax.plot(s, smooth(v, smooth_factor), color=c, linewidth=2, label=label)
    ax.set_title("梯度范数", fontsize=14, fontweight="bold")
    ax.set_xlabel("步数 / Epoch"); ax.set_ylabel("||grad||")
    ax.legend(); ax.grid(True, alpha=0.3)

    # ---- 图4: 学习率 ----
    ax = axes[1, 1]
    for tag, label, c in [
        ("LR/dense", "Dense 学习率 (AdamW)", "#1f77b4"),
        ("LR/sparse", "Embedding 学习率 (Adagrad)", "#ff7f0e"),
    ]:
        if tag in scalars:
            s = np.array([x[0] for x in scalars[tag]])
            v = np.array([x[1] for x in scalars[tag]])
            ax.plot(s, v, color=c, linewidth=2, marker="o", markersize=3, label=label)
    ax.set_title("学习率变化", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("学习率")
    ax.legend(); ax.grid(True, alpha=0.3)

    fig.suptitle("PCVRHyFormer 训练监控", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"[完成] 图表已保存: {output}")
    plt.close(fig)


def print_summary(scalars: dict):
    """打印训练摘要."""
    print("\n" + "=" * 50)
    print("  训练结果摘要")
    print("=" * 50)

    for tag, name in [
        ("AUC/valid", "验证集 AUC"),
        ("LogLoss/valid", "验证集 LogLoss"),
        ("Loss/train_epoch", "最终训练 Loss"),
    ]:
        if tag in scalars and scalars[tag]:
            vals = [x[1] for x in scalars[tag]]
            last = vals[-1]
            best = max(vals) if "AUC" in tag else min(vals)
            if tag == "AUC/valid":
                print(f"  {name:　<14s}: 最优 {best:.4f} | 最终 {last:.4f}")
            else:
                print(f"  {name:　<14s}: 最优 {best:.4f} | 最终 {last:.4f}")

    print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(description="训练曲线可视化（中文）")
    parser.add_argument("--logdir", default="tf_events", help="TensorBoard 日志目录")
    parser.add_argument("--output", default="training_curves.png", help="输出图片路径")
    parser.add_argument("--smooth", type=float, default=0.6,
                        help="平滑系数 (0=不平滑, 0.6=默认)")
    args = parser.parse_args()

    if not os.path.isdir(args.logdir):
        print(f"[错误] 找不到日志目录: {args.logdir}")
        print("请先运行训练 (run_demo.bat), 生成 tf_events 后再执行本脚本.")
        sys.exit(1)

    files = find_event_files(args.logdir)
    if not files:
        print(f"[错误] 在 {args.logdir} 中没有找到 TensorBoard 事件文件")
        sys.exit(1)

    print(f"找到 {len(files)} 个事件文件")
    scalars = read_all_scalars(files)
    if not scalars:
        print("[错误] 事件文件中没有标量数据")
        sys.exit(1)

    print(f"读取到 {len(scalars)} 条指标: {', '.join(scalars.keys())}")
    print_summary(scalars)
    plot(scalars, args.output, args.smooth)


if __name__ == "__main__":
    main()
