"""
策略回测可视化模块
==================
依赖: pip install matplotlib
"""

import csv
import os
from typing import List, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
import numpy as np
from datetime import datetime


# 中文字体
plt.rcParams["font.sans-serif"] = ["Heiti TC", "PingFang HK", "STHeiti", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def load_results(equity_path: str, trades_path: str):
    """加载回测结果CSV"""
    records = []
    trades = []

    with open(equity_path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["total_value"] = float(r["total_value"])
            r["cash"] = float(r["cash"])
            records.append(r)

    if os.path.exists(trades_path):
        with open(trades_path) as f:
            reader = csv.DictReader(f)
            for t in reader:
                t["shares"] = int(t["shares"])
                t["price"] = float(t["price"])
                t["value"] = float(t["value"])
                trades.append(t)

    return records, trades


def calc_drawdown(values: List[float]) -> (np.ndarray, float, int, int):
    """计算最大回撤"""
    peak = np.maximum.accumulate(values)
    dd = (peak - values) / peak
    max_dd = np.max(dd)
    max_dd_end = np.argmax(dd)
    max_dd_start = np.argmax(values[:max_dd_end + 1])
    return dd, max_dd, max_dd_start, max_dd_end


def plot_equity_curve(records: List[Dict], trades: List[Dict],
                     output_path: str = "results/chart.png"):
    """生成完整回测分析图表（四面板）"""
    dates = [datetime.strptime(r["date"], "%Y%m%d") for r in records]
    values = [r["total_value"] for r in records]
    cash = [r["cash"] for r in records]

    dd, max_dd, dd_start, dd_end = calc_drawdown(values)

    # 创建持仓序列
    hold_matrix = {}
    hold_codes_set = set()
    for r in records:
        h = r.get("holdings", "")
        if h:
            parts = h.split(";")
            items = {}
            for p in parts:
                if ":" in p and "@" in p:
                    code = p.split(":")[0]
                    hold_codes_set.add(code)
                    items[code] = 1.0  # binary: held or not
            hold_matrix[r["date"]] = items

    init = values[0]
    total_ret = (values[-1] / init - 1) * 100

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 0.6, 0.3]})
    fig.suptitle(f"十五五最新行业ETF 轮动策略 — 回测 ({records[0]['date']} ~ {records[-1]['date']})",
                 fontsize=14, fontweight="bold", y=0.98)

    # ─── Panel 1: Equity Curve ───
    ax1 = axes[0]
    ax1.plot(dates, values, color="#2563eb", linewidth=1.2, label="净值")
    ax1.axhline(y=init, color="#94a3b8", linewidth=0.8, linestyle="--", alpha=0.6, label="初始资金")
    ax1.fill_between(dates, init, values, where=(np.array(values) >= init),
                     color="#22c55e", alpha=0.08, interpolate=True)
    ax1.fill_between(dates, init, values, where=(np.array(values) < init),
                     color="#ef4444", alpha=0.08, interpolate=True)

    # Buy signals
    if trades:
        trade_dates = [datetime.strptime(t["date"], "%Y%m%d") for t in trades]
        trade_values = []
        for td in trade_dates:
            idx = dates.index(td) if td in dates else -1
            trade_values.append(values[idx] if idx >= 0 else 0)
        ax1.scatter(trade_dates, trade_values, color="#f59e0b", s=30,
                   marker="^", alpha=0.7, zorder=5, label="买入信号")

    ax1.set_ylabel("组合净值 (¥)")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"¥{x:,.0f}"))
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.2)
    ax1.text(0.01, 0.95, f"总收益 {total_ret:+.2f}%",
             transform=ax1.transAxes, fontsize=11, fontweight="bold",
             color="#22c55e" if total_ret > 0 else "#ef4444",
             verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # ─── Panel 2: Drawdown ───
    ax2 = axes[1]
    ax2.fill_between(dates, 0, -dd * 100, color="#ef4444", alpha=0.4, linewidth=0)
    ax2.plot(dates, -dd * 100, color="#dc2626", linewidth=0.8)
    ax2.axvline(x=dates[dd_start], color="#f97316", linewidth=0.8, linestyle=":", alpha=0.7)
    ax2.axvline(x=dates[dd_end], color="#f97316", linewidth=0.8, linestyle=":", alpha=0.7)

    # 标注最大回撤
    mid_idx = (dd_start + dd_end) // 2
    ax2.annotate(f"最大回撤 {max_dd*100:.2f}%",
                xy=(dates[dd_end], -dd[dd_end] * 100),
                xytext=(dates[mid_idx], -dd[dd_end] * 100 - 3),
                fontsize=9, color="#dc2626",
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))

    ax2.set_ylabel("回撤 (%)")
    ax2.set_ylim(-max(max_dd * 100 * 1.3, 5), 2)
    ax2.grid(True, alpha=0.2)

    # ─── Panel 3: Position width ───
    ax3 = axes[2]
    position_ratios = []
    for r in records:
        h = r.get("holdings", "")
        pos_count = len(h.split(";")) if h else 0
        position_ratios.append(pos_count)
    ax3.fill_between(dates, position_ratios, color="#6366f1", alpha=0.5, step="mid")
    ax3.set_ylabel("持仓数")
    ax3.set_ylim(0, max(position_ratios) * 1.5 + 0.5 if max(position_ratios) > 0 else 1.5)
    ax3.grid(True, alpha=0.2)

    # ─── Panel 4: Cash ratio ───
    ax4 = axes[3]
    cash_ratio = [c / v * 100 for c, v in zip(cash, values)]
    ax4.fill_between(dates, cash_ratio, color="#a855f7", alpha=0.4, step="mid")
    ax4.set_ylabel("现金比(%)")
    ax4.set_xlabel("交易日期")
    ax4.set_ylim(-5, 105)
    ax4.grid(True, alpha=0.2)

    # X-axis formatting
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator())

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  图表已保存 → {output_path}")

    return output_path


def run_visualization(results_dir: str = "results"):
    """便捷入口"""
    eq_path = os.path.join(results_dir, "equity.csv")
    tr_path = os.path.join(results_dir, "trades.csv")
    out_path = os.path.join(results_dir, "chart.png")

    if not os.path.exists(eq_path):
        print(f"  错误: 找不到 {eq_path}")
        return None

    records, trades = load_results(eq_path, tr_path)
    return plot_equity_curve(records, trades, out_path)


if __name__ == "__main__":
    run_visualization()
