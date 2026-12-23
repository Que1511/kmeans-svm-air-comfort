# -*- coding: utf-8 -*-
"""
实验七  K-Means 与 SVM 结合：智能空调舒适度判断

流程（对应实验说明与流程图）：
    任务1  读取 air_comfort.csv → train_test_split(30%, random_state=0) → StandardScaler
    任务2  SVC(rbf, C=1) 用全部训练集训练 → 训练时间、测试集指标
    任务3  k=100：两类分别 KMeans → 2k 个簇中心 → 第一次训练 SVC → support_ 找出
           是支持向量的中心 → 这些簇取回原始样本，其余簇只留中心 → 第二次训练 SVC
    任务4  k = 10、20、50、100、200 重复任务3 → 表格
    任务5  图1、图2、图3
    附加   思考题3：C = 0.1、10，k = 100

运行：python main.py
输出：results/ 下的 结果数据.json、3 张图，以及控制台打印的报告数据
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------------------------------------------------
# 全局设置
# ----------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "..", "实验材料", "air_comfort.csv")
OUT_DIR = os.path.join(BASE, "..", "实验结果")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 0
TEST_SIZE = 0.3
KERNEL = "rbf"
C_DEFAULT = 1.0

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei",
                                   "SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ----------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------
def evaluate(model, X, y):
    """在测试集上计算准确率、精确率、召回率、F1（正类为 1 舒适）"""
    y_pred = model.predict(X)
    return {
        "acc": accuracy_score(y, y_pred),
        "pre": precision_score(y, y_pred, pos_label=1, zero_division=0),
        "rec": recall_score(y, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y, y_pred, pos_label=1, zero_division=0),
    }


def fmt(d):
    return (f"准确率={d['acc']:.4f}  精确率={d['pre']:.4f}  "
            f"召回率={d['rec']:.4f}  F1={d['f1']:.4f}")


# ----------------------------------------------------------------------
# 任务 1  读取、划分、标准化
# ----------------------------------------------------------------------
def task1():
    df = pd.read_csv(DATA_PATH)
    X = df[["temperature", "humidity"]].values.astype(float)
    y = df["comfort"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=None)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)   # 只用训练集 fit
    X_test_s = scaler.transform(X_test)         # 测试集用同样的均值、标准差

    print("=" * 70)
    print("任务1  读取、划分、标准化")
    print("=" * 70)
    print(f"总条数：{len(df)}")
    print(f"舒适(1)的条数：{int((y == 1).sum())}；不舒适(0)的条数：{int((y == 0).sum())}")
    print(f"训练集：{len(y_train)} 条（0 类 {int((y_train == 0).sum())} 条，1 类 {int((y_train == 1).sum())} 条）")
    print(f"测试集：{len(y_test)} 条（0 类 {int((y_test == 0).sum())} 条，1 类 {int((y_test == 1).sum())} 条）")
    print(f"标准化前训练集均值 {X_train.mean(axis=0)}，标准差 {X_train.std(axis=0)}")
    print()

    info = {
        "total": int(len(df)),
        "comfort_1": int((y == 1).sum()),
        "comfort_0": int((y == 0).sum()),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_0": int((y_train == 0).sum()),
        "train_1": int((y_train == 1).sum()),
        "test_0": int((y_test == 0).sum()),
        "test_1": int((y_test == 1).sum()),
    }
    return X, y, scaler, X_train_s, X_test_s, y_train, y_test, info


# ----------------------------------------------------------------------
# 任务 2  对比模型：全部训练集直接训练 SVM
# ----------------------------------------------------------------------
def task2(X_train_s, y_train, X_test_s, y_test):
    t0 = time.time()
    model = SVC(kernel=KERNEL, C=C_DEFAULT)
    model.fit(X_train_s, y_train)
    train_time = time.time() - t0
    m = evaluate(model, X_test_s, y_test)

    print("=" * 70)
    print("任务2  全部训练集直接训练 SVM")
    print("=" * 70)
    print(f"训练样本数：{len(y_train)}")
    print(f"训练时间：{train_time:.3f} s")
    print(f"支持向量个数：{int(model.n_support_.sum())}（0 类 {int(model.n_support_[0])}，1 类 {int(model.n_support_[1])}）")
    print(f"测试集：{fmt(m)}")
    print()
    res = {"train_time": train_time, "n_train": int(len(y_train)),
           "n_support": int(model.n_support_.sum()),
           "n_support_0": int(model.n_support_[0]),
           "n_support_1": int(model.n_support_[1]),
           **m}
    return model, res


# ----------------------------------------------------------------------
# 任务 3  K-Means + SVM
# ----------------------------------------------------------------------
def kmeans_svm(X_train_s, y_train, X_test_s, y_test, k, C=C_DEFAULT, verbose=True):
    """按流程图实现：两类分别 KMeans → 2k 中心 → 第一次 SVM → support_ →
    是支持向量的簇取回原始样本，其余簇只留中心 → 第二次 SVM"""
    t_start = time.time()

    # 1) 按标签分成 0 类、1 类，各自 K-Means 聚成 k 群
    centers_list, center_label_list, cluster_of = [], [], {}
    for c in (0, 1):
        Xc = X_train_s[y_train == c]
        km = KMeans(n_clusters=k, n_init=1, random_state=RANDOM_STATE)
        km.fit(Xc)
        centers_list.append(km.cluster_centers_)
        center_label_list.append(np.full(k, c, dtype=int))
        cluster_of[c] = km.labels_
    centers = np.vstack(centers_list)                     # (2k, 2)
    center_y = np.concatenate(center_label_list)          # (2k,)
    t_cluster = time.time() - t_start

    # 2) 第一次训练 SVM：只用 2k 个簇中心
    t0 = time.time()
    svm1 = SVC(kernel=KERNEL, C=C)
    svm1.fit(centers, center_y)
    t_first = time.time() - t0

    # 3) 看哪些中心是支持向量
    is_sv = np.zeros(2 * k, dtype=bool)
    is_sv[svm1.support_] = True
    sv_center_0 = int(np.sum(is_sv & (center_y == 0)))
    sv_center_1 = int(np.sum(is_sv & (center_y == 1)))

    # 4) 取回样本：中心是支持向量的簇 → 整簇原始样本；其余簇 → 只留中心
    t0 = time.time()
    X_parts, y_parts = [], []
    n_returned = 0
    n_center_only = 0
    for c in (0, 1):
        Xc = X_train_s[y_train == c]
        lab = cluster_of[c]
        sv_local = is_sv[c * k:(c + 1) * k]
        keep = sv_local[lab]                 # 该样本所在簇的中心是支持向量
        n_returned += int(keep.sum())
        n_center_only += int(np.sum(~sv_local))
        X_parts.append(Xc[keep])
        y_parts.append(np.full(int(keep.sum()), c, dtype=int))
        X_parts.append(centers[c * k:(c + 1) * k][~sv_local])
        y_parts.append(np.full(int(np.sum(~sv_local)), c, dtype=int))
    X2 = np.vstack(X_parts)
    y2 = np.concatenate(y_parts)

    # 5) 第二次训练 SVM
    svm2 = SVC(kernel=KERNEL, C=C)
    svm2.fit(X2, y2)
    t_second = time.time() - t0          # 取回样本 + 第二次训练
    t_total = time.time() - t_start      # 从聚类开始到第二次训练结束

    m1 = evaluate(svm1, X_test_s, y_test)
    m2 = evaluate(svm2, X_test_s, y_test)

    if verbose:
        print("=" * 70)
        print(f"任务3  K-Means + SVM（k = {k}，C = {C}）")
        print("=" * 70)
        print(f"簇中心总数：{2 * k}（每类 {k} 个）")
        print(f"第一次训练后是支持向量的簇中心：{sv_center_0 + sv_center_1} 个"
              f"（0 类 {sv_center_0} 个，1 类 {sv_center_1} 个）")
        print(f"取回的原始样本：{n_returned} 条；只留中心的簇：{n_center_only} 个；"
              f"第二次训练样本总数：{len(y2)} 条")
        print(f"第一次 SVM 的支持向量个数：{int(svm1.n_support_.sum())}；"
              f"第二次 SVM 的支持向量个数：{int(svm2.n_support_.sum())}")
        print(f"时间：聚类 {t_cluster:.3f} s；第一次训练 {t_first:.3f} s；"
              f"取回样本+第二次训练 {t_second:.3f} s；总时间 {t_total:.3f} s")
        print(f"第一次训练 SVM（只用簇中心）测试集：{fmt(m1)}")
        print(f"第二次训练 SVM（最终模型）测试集：{fmt(m2)}")
        print()

    return {
        "k": k, "C": C,
        "n_centers": 2 * k,
        "sv_centers": sv_center_0 + sv_center_1,
        "sv_centers_0": sv_center_0,
        "sv_centers_1": sv_center_1,
        "n_returned": n_returned,
        "n_center_only": n_center_only,
        "n_train_2nd": int(len(y2)),
        "n_support_1st": int(svm1.n_support_.sum()),
        "n_support_2nd": int(svm2.n_support_.sum()),
        "t_cluster": t_cluster,
        "t_first": t_first,
        "t_second": t_second,
        "t_total": t_total,
        "first": m1,
        "second": m2,
        # 供画图使用
        "_centers": centers, "_center_y": center_y, "_is_sv": is_sv,
        "_svm1": svm1, "_svm2": svm2, "_cluster_of": cluster_of,
    }


# ----------------------------------------------------------------------
# 任务 5  画图
# ----------------------------------------------------------------------
def plot_fig1(res100, X_train_s, y_train, scaler):
    """图1  簇中心和支持向量（k=100，原始单位）"""
    rng = np.random.RandomState(RANDOM_STATE)
    n_show = 3000
    idx = rng.choice(len(y_train), n_show, replace=False)
    Xs = scaler.inverse_transform(X_train_s[idx])
    ys = y_train[idx]
    C = scaler.inverse_transform(res100["_centers"])
    cy = res100["_center_y"]
    is_sv = res100["_is_sv"]

    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=160)
    # 浅色原始样本
    ax.scatter(Xs[ys == 0, 0], Xs[ys == 0, 1], s=8, c="#f4b6b6", alpha=0.55,
               linewidths=0, label="训练样本 0 类（不舒适）")
    ax.scatter(Xs[ys == 1, 0], Xs[ys == 1, 1], s=8, c="#a9c8ee", alpha=0.55,
               linewidths=0, label="训练样本 1 类（舒适）")
    # 簇中心：两类不同颜色、形状
    c0 = C[cy == 0]; c1 = C[cy == 1]
    ax.scatter(c0[:, 0], c0[:, 1], s=34, c="#c0392b", marker="o",
               edgecolors="white", linewidths=0.5, label="簇中心 0 类", zorder=3)
    ax.scatter(c1[:, 0], c1[:, 1], s=46, c="#1f4e9c", marker="^",
               edgecolors="white", linewidths=0.5, label="簇中心 1 类", zorder=3)
    # 支持向量中心圈出来
    ax.scatter(C[is_sv, 0], C[is_sv, 1], s=150, facecolors="none",
               edgecolors="black", linewidths=1.4, zorder=4,
               label=f"中心是支持向量的簇（共 {int(is_sv.sum())} 个）")
    ax.set_xlabel("室内温度（℃）")
    ax.set_ylabel("相对湿度（%）")
    ax.set_title("图1  k=100 时的簇中心与支持向量中心（训练集抽取 3000 个样本作背景）")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92, markerscale=1.2)
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, "图1_簇中心与支持向量.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fig2(base_model, res100, X_test_s, y_test, scaler, base_res):
    """图2  分类区域对比（左：全部数据直接训练；右：k=100 第二次训练）"""
    Xte = scaler.inverse_transform(X_test_s)
    # 网格（原始单位）
    x_min, x_max = Xte[:, 0].min() - 0.5, Xte[:, 0].max() + 0.5
    y_min, y_max = Xte[:, 1].min() - 1, Xte[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 320),
                         np.linspace(y_min, y_max, 320))
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_s = scaler.transform(grid)

    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.choice(len(y_test), 500, replace=False)
    cmap_bg = ListedColormap(["#f9d6d6", "#d6e4f7"])

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=160, sharey=True)
    for ax, model, title, t, f1 in [
        (axes[0], base_model, "全部训练集直接训练的 SVM", base_res["train_time"], base_res["f1"]),
        (axes[1], res100["_svm2"], "K-Means + SVM（k=100，第二次训练）", res100["t_total"], res100["second"]["f1"]),
    ]:
        zz = model.predict(grid_s).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], cmap=cmap_bg, alpha=0.9)
        ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1.0, linestyles="--")
        ax.scatter(Xte[idx][y_test[idx] == 0, 0], Xte[idx][y_test[idx] == 0, 1],
                   s=10, c="#c0392b", alpha=0.75, linewidths=0, label="测试样本 0 类")
        ax.scatter(Xte[idx][y_test[idx] == 1, 0], Xte[idx][y_test[idx] == 1, 1],
                   s=10, c="#1f4e9c", alpha=0.75, linewidths=0, label="测试样本 1 类")
        ax.set_title(f"{title}\n训练时间 {t:.3f} s，F1 = {f1:.4f}", fontsize=10.5)
        ax.set_xlabel("室内温度（℃）")
        ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max)
        ax.grid(alpha=0.15, linestyle=":")
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, markerscale=1.3)
    axes[0].set_ylabel("相对湿度（%）")
    fig.suptitle("图2  两个模型在（温度，湿度）平面上的分类区域对比", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(OUT_DIR, "图2_分类区域对比.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_fig3(rows, base_res):
    """图3  k 的影响：左总时间，右 F1，水平虚线为全部数据直接训练"""
    ks = [r["k"] for r in rows]
    ts = [r["t_total"] for r in rows]
    f1s = [r["second"]["f1"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=160)
    ax = axes[0]
    ax.plot(ks, ts, "o-", color="#1f4e9c", lw=1.8, ms=6, label="K-Means + SVM 总时间")
    ax.axhline(base_res["train_time"], ls="--", color="#c0392b", lw=1.4,
               label=f"全部数据直接训练（{base_res['train_time']:.2f} s）")
    ax.set_xlabel("参数 k（每类簇数）")
    ax.set_ylabel("总时间（s）")
    ax.set_title("总时间随 k 的变化")
    ax.set_xticks(ks)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(ks, f1s, "s-", color="#1f4e9c", lw=1.8, ms=6, label="K-Means + SVM 的 F1")
    ax.axhline(base_res["f1"], ls="--", color="#c0392b", lw=1.4,
               label=f"全部数据直接训练（F1 = {base_res['f1']:.4f}）")
    ax.set_xlabel("参数 k（每类簇数）")
    ax.set_ylabel("测试集 F1")
    ax.set_title("F1 随 k 的变化")
    ax.set_xticks(ks)
    ax.set_ylim(min(min(f1s), base_res["f1"]) - 0.01, max(max(f1s), base_res["f1"]) + 0.006)
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(fontsize=8)

    fig.suptitle("图3  参数 k 对总时间和 F1 的影响（水平虚线为全部数据直接训练的结果）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(OUT_DIR, "图3_k的影响.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------
def main():
    X, y, scaler, X_train_s, X_test_s, y_train, y_test, info = task1()
    base_model, base_res = task2(X_train_s, y_train, X_test_s, y_test)

    # 任务 3：k = 100 的完整过程（保留模型用于画图）
    res100 = kmeans_svm(X_train_s, y_train, X_test_s, y_test, k=100, C=C_DEFAULT)

    # 任务 4：k 取不同的值
    rows = []
    for k in [10, 20, 50, 100, 200]:
        # k=100 直接复用任务3 的结果，保证同一份报告里数值一致
        r = res100 if k == 100 else kmeans_svm(
            X_train_s, y_train, X_test_s, y_test, k=k, C=C_DEFAULT, verbose=False)
        rows.append(r)
        print(f"k={k:<4d} 支持向量中心 {r['sv_centers']:>3d}/{r['n_centers']:<4d} "
              f"第二次训练样本 {r['n_train_2nd']:>5d}  总时间 {r['t_total']:6.3f} s  "
              f"F1 {r['second']['f1']:.4f}")
    print()

    # 思考题 3：C = 0.1、10，k = 100
    print("=" * 70)
    print("思考题3  C 取 0.1、10（k = 100）")
    print("=" * 70)
    c_rows = []
    for C in [0.1, 10.0]:
        r = kmeans_svm(X_train_s, y_train, X_test_s, y_test, k=100, C=C, verbose=False)
        c_rows.append(r)
        print(f"C={C:<5} 支持向量中心 {r['sv_centers']:>3d}/200  第二次训练样本 {r['n_train_2nd']:>5d}  "
              f"总时间 {r['t_total']:.3f} s  总SV(第二次) {r['n_support_2nd']:>4d}  F1 {r['second']['f1']:.4f}  "
              f"准确率 {r['second']['acc']:.4f}")
    print()

    # 任务 5：画图
    p1 = plot_fig1(res100, X_train_s, y_train, scaler)
    p2 = plot_fig2(base_model, res100, X_test_s, y_test, scaler, base_res)
    p3 = plot_fig3(rows, base_res)
    print("图片已保存：")
    for p in (p1, p2, p3):
        print("  ", os.path.abspath(p))

    # 保存结果数据（去掉模型对象）
    def clean(r):
        return {k: v for k, v in r.items() if not k.startswith("_")}

    out = {
        "task1": info,
        "task2": base_res,
        "task3_k100": clean(res100),
        "task4_table": [dict(k=r["k"], sv_centers=r["sv_centers"], n_centers=r["n_centers"],
                             n_train_2nd=r["n_train_2nd"], t_total=r["t_total"],
                             f1=r["second"]["f1"], acc=r["second"]["acc"],
                             pre=r["second"]["pre"], rec=r["second"]["rec"],
                             t_cluster=r["t_cluster"], t_first=r["t_first"],
                             t_second=r["t_second"], sv_centers_0=r["sv_centers_0"],
                             sv_centers_1=r["sv_centers_1"], n_returned=r["n_returned"],
                             n_center_only=r["n_center_only"]) for r in rows],
        "task4_first": [dict(k=r["k"], **r["first"]) for r in rows],
        "q3_C": [dict(C=r["C"], sv_centers=r["sv_centers"], n_train_2nd=r["n_train_2nd"],
                      t_total=r["t_total"], n_support_2nd=r["n_support_2nd"],
                      f1=r["second"]["f1"], acc=r["second"]["acc"],
                      pre=r["second"]["pre"], rec=r["second"]["rec"],
                      t_cluster=r["t_cluster"], t_first=r["t_first"],
                      t_second=r["t_second"], sv_centers_0=r["sv_centers_0"],
                      sv_centers_1=r["sv_centers_1"], n_center_only=r["n_center_only"]) for r in c_rows],
    }
    with open(os.path.join(OUT_DIR, "结果数据.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n结果数据已保存：", os.path.join(OUT_DIR, "结果数据.json"))


if __name__ == "__main__":
    main()