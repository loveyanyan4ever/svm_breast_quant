"""Regenerate the two figures from saved CSVs without fitting a model."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
NAVY = "#172F4D"
TEAL = "#007B72"
ORANGE = "#C65023"
GRAY = "#57677C"


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((s for s in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC",
                               "SimHei", "WenQuanYi Zen Hei"] if s in fonts), "DejaVu Sans")
    plt.rcParams.update({"font.family": family, "font.size": 11, "axes.unicode_minus": False,
                         "text.color": NAVY, "axes.labelcolor": GRAY, "xtick.color": GRAY,
                         "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#CFDAE3",
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True})


def plot():
    style()
    scores = pd.read_csv(OUT / "test_metrics.csv").set_index("scheme")
    valid = pd.read_csv(OUT / "oof_metrics.csv").set_index("scheme").loc[scores.index]
    sizes = pd.read_csv(OUT / "storage.csv").set_index("scheme").loc[scores.index]
    x = np.arange(len(scores))
    fig, (ax, bar) = plt.subplots(2, 1, figsize=(11, 7.7), gridspec_kw={"height_ratios": [1.4, 1]})
    fig.subplots_adjust(left=.085, right=.965, top=.84, bottom=.115, hspace=.42)
    fig.text(.048, .925, "RBF-SVM 量化后的分类表现与模型大小", fontsize=19, weight="bold")
    fig.text(.05, .875, "同一组支持向量与系数逐级降低存储精度  /  加载后统一使用 FP32 运算",
             color=GRAY, fontsize=11)
    for a in [ax, bar]:
        a.set_xlim(-.5, len(scores)-.5)
        a.set_xticks(x, scores.index)
        a.grid(axis="y", color="#E1E9F0")
        a.tick_params(pad=7)
    ax.axvspan(1.6, 2.4, color="#DEF2EC")
    ax.plot(x, 100*valid.accuracy, lw=1.9, marker="s", ls="--", color="#8091A6", label="训练集折外准确率")
    ax.plot(x, 100*scores.recall_mal, lw=2, marker="^", color=ORANGE, label="测试集恶性召回率")
    ax.plot(x, 100*scores.accuracy, lw=2.5, marker="o", color=TEAL, label="测试集准确率")
    ax.set_ylim(28, 106)
    ax.set_yticks([40, 60, 80, 100], ["40%", "60%", "80%", "100%"])
    ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=10)
    for i in (2, 6, 8):
        ax.annotate(f"{scores.accuracy.iloc[i]:.2%}", (i, 100*scores.accuracy.iloc[i]),
                    xytext={2: (0, -21), 6: (-10, -35), 8: (-18, 0)}[i],
                    textcoords="offset points", ha="right" if i == 8 else "center",
                    color=TEAL, weight="bold")
    bar.bar(x, sizes.file_bytes, color=[TEAL if i == 2 else NAVY for i in x], width=.57)
    bar.set_ylim(0, 7900)
    bar.set_yticks([0, 2000, 4000, 6000])
    bar.set_title("推理文件大小（字节）", loc="left", fontsize=12, weight="bold", color=NAVY)
    for i, value in enumerate(sizes.file_bytes):
        bar.text(i, value+160, f"{value:,}", ha="center", color=TEAL if i==2 else NAVY)
    fig.text(.05, .025, "折外预测共 455 条，测试集共 114 条。文件包含标准化参数、核参数、系数、量化尺度和文件头。",
             color=GRAY, fontsize=10)
    fig.savefig(OUT/"tradeoff.png", dpi=170)
    plt.close(fig)

    pred = pd.read_csv(OUT/"test_predictions.csv")
    wide = pred.pivot(index="sample_id", columns="scheme", values="margin_benign")
    cases = wide[(wide.FP32 >= 0) != (wide.INT4 >= 0)].sort_values("FP32")
    if cases.empty:
        cases = wide.loc[wide.FP32.abs().nsmallest(4).index]
    save = cases[["FP32", "INT8", "INT6", "INT4"]].copy()
    save["y_raw"] = pred[pred.scheme == "FP32"].set_index("sample_id").y_raw
    save.to_csv(OUT/"case_study.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(10, 2.5+.75*len(cases)))
    fig.subplots_adjust(left=.14, right=.94, top=.76, bottom=.18)
    fig.text(.05, .87, "从 FP32 到 INT4，哪些样本越过了分类边界？", fontsize=17, weight="bold")
    ax.axvline(0, color=NAVY, lw=1.4, ls="--")
    ax.grid(axis="x", color="#E1E9F0")
    for i, row in enumerate(cases.itertuples()):
        ax.plot([row.FP32, row.INT4], [i, i], color="#B6C7D4", lw=2)
        for field, color in [("FP32", TEAL), ("INT4", ORANGE)]:
            value = getattr(row, field)
            ax.scatter(value, i, s=68, color=color, label=field if i == 0 else None, zorder=5)
            ax.annotate(f"{value:+.3f}", (value, i), ha="left" if value>=0 else "right",
                        xytext=(8 if value>=0 else -8, -4), textcoords="offset points", color=color)
    ax.set_yticks(range(len(cases)), [f"样本 {j}" for j in cases.index])
    ax.set_ylim(-.65, len(cases)-.3)
    ax.margins(x=.17)
    ax.legend(ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.18))
    ax.set_xlabel("决策分数     /     负值判为恶性，非负值判为良性", labelpad=8)
    fig.savefig(OUT/"boundary.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
