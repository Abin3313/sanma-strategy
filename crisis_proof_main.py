#!/usr/bin/env python3
"""
Crisis-Proof Alpha — A股适配版 本地回测入口
=============================================
基于 Melnyk 2025 SSRN 论文思想，移植到 A 股 ETF 市场。

核心特征:
  - 多时间维度加权动量 DTR = 0.50×ROC(8w) + 0.25×ROC(16w) + 0.25×ROC(32w)
  - 绝对动量过滤（沪深300 > 200日均线）
  - 持动量最强前3名，等权
  - 自适应仓位（牛市满仓/熊市半仓）
  - 5% 跟踪止损
  - 周频调仓

用法:
    python crisis_proof_main.py
    python crisis_proof_main.py --start 20210101 --end 20260604
    python crisis_proof_main.py --output ./results
    python crisis_proof_main.py --debug
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.fetchers import LocalCsvDataFetcher, TushareDataFetcher
from backtest.crisis_proof_config import (
    CRISIS_PROOF_CODES, CRISIS_PROOF_NAMES, ASSET_CATEGORIES,
    STRATEGY_PARAMS, BACKTEST_PARAMS, CASH_ETF, CASH_NAME,
    BENCHMARK_ETF, BENCHMARK_NAME,
)
from backtest.crisis_proof_engine import (
    CrisisProofEngine, calc_performance, print_performance
)

TUSHARE_TOKEN = "2876ea85cb005fb5fa17c809a98174f2d5aae8b1f830110a5ead6211"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Crisis-Proof Alpha（A股版）回测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", default="20210101",
                        help="回测起始 YYYYMMDD")
    parser.add_argument("--end", default="20260604",
                        help="回测结束 YYYYMMDD")
    parser.add_argument("--output", default=None,
                        help="结果导出目录")
    parser.add_argument("--debug", action="store_true",
                        help="启用 debug 日志")
    parser.add_argument("--remote", action="store_true",
                        help="使用 Tushare API 远程拉取")
    parser.add_argument("--refresh", action="store_true",
                        help="强制刷新缓存")
    return parser.parse_args()


def setup_logging(debug: bool):
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def export_results(records, trades, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # 净值曲线
    eq_path = os.path.join(output_dir, "equity.csv")
    with open(eq_path, "w", encoding="utf-8") as f:
        f.write("date,total_value,cash,regime,holdings\n")
        for r in records:
            codes = ";".join(f"{c[0]}:{c[1]}股@{c[2]}" for c in r.holdings)
            f.write(f"{r.date},{r.total_value},{r.cash},{r.regime},{codes}\n")
    print(f"  净值曲线 → {eq_path}")

    # 交易记录
    if trades:
        tr_path = os.path.join(output_dir, "trades.csv")
        import csv
        with open(tr_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "date", "code", "action", "shares", "price", "value"])
            writer.writeheader()
            writer.writerows(trades)
        print(f"  交易记录 → {tr_path}")

    # DTR 得分变化
    score_path = os.path.join(output_dir, "dtr_scores.csv")
    with open(score_path, "w", encoding="utf-8") as f:
        codes = CRISIS_PROOF_CODES
        f.write("date," + ",".join(CRISIS_PROOF_NAMES.get(c, c) for c in codes) + "\n")
        for r in records:
            if r.scores:
                row = [r.date]
                for c in codes:
                    row.append(str(r.scores.get(c, "")))
                f.write(",".join(row) + "\n")
    print(f"  DTR评分 → {score_path}")


def main():
    args = parse_args()
    setup_logging(args.debug)

    import pandas as pd
    import numpy as np

    print(f"{'=' * 55}")
    print(f"  Crisis-Proof Alpha（A股版）")
    print(f"  DTR = 0.50×8w + 0.25×16w + 0.25×32w")
    print(f"  绝对动量 + 5%跟踪止损 + 自适应仓位")
    print(f"{'=' * 55}")
    print(f"  初始资金:    ¥{BACKTEST_PARAMS['initial_cash']:>10,}")
    print(f"  ETF池:       {len(CRISIS_PROOF_CODES)} 只 + {BENCHMARK_NAME}")
    print(f"  持仓数量:    {STRATEGY_PARAMS['top_n']} 只")
    print(f"  回调区间:    {args.start} → {args.end}")
    print()

    run_start = pd.Timestamp.now()

    # ══════════════════════════════════════════════════════════
    # 1. 数据加载
    # ══════════════════════════════════════════════════════════

    print("[1/2] 加载数据...")
    all_codes = list(set(CRISIS_PROOF_CODES + [CASH_ETF, BENCHMARK_ETF]))
    if args.remote:
        fetcher = TushareDataFetcher(TUSHARE_TOKEN)
        fetcher.fetch_all(all_codes,
                          args.start, args.end,
                          force_refresh=args.refresh)
    else:
        fetcher = LocalCsvDataFetcher()
        fetcher.fetch_all(all_codes,
                          args.start, args.end)
        if not args.refresh:
            try:
                fetcher.extend_from_tushare(TUSHARE_TOKEN, args.end)
            except Exception:
                logger = logging.getLogger()
                logger.warning("Tushare 补齐失败，继续使用本地数据")

    if not fetcher.get_trading_days():
        print("\n  ❌ 未获取到数据")
        sys.exit(1)

    print(f"  交易日: {len(fetcher.get_trading_days())} 天")

    # ══════════════════════════════════════════════════════════
    # 2. 运行回测
    # ══════════════════════════════════════════════════════════

    print("\n[2/2] 运行 Crisis-Proof Alpha 策略回测...")
    engine = CrisisProofEngine(
        data_fetcher=fetcher,
        strategy_params=STRATEGY_PARAMS,
        backtest_params=BACKTEST_PARAMS,
    )
    records = engine.run(args.start, args.end, etf_codes=CRISIS_PROOF_CODES)

    if not records:
        print("\n  ❌ 未产生净值记录")
        sys.exit(1)

    # ══════════════════════════════════════════════════════════
    # 3. 绩效分析
    # ══════════════════════════════════════════════════════════

    perf = calc_performance(records)
    print_performance(perf)

    # 资产类别持仓分析
    print(f"\n  持仓资产类别分布（最近20日）:")
    recent = records[-20:] if len(records) >= 20 else records
    cat_counts = {cat: 0 for cat in ASSET_CATEGORIES}
    for r in recent:
        if r.holdings:
            codes_in_portfolio = set(c[0] for c in r.holdings)
            for cat, etfs in ASSET_CATEGORIES.items():
                if any(c in codes_in_portfolio for c in etfs):
                    cat_counts[cat] = cat_counts.get(cat, 0) + 1
    for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
        pct = cnt / len(recent) * 100
        print(f"    {cat}: {pct:.0f}% 天数有持仓")

    # 市场状态占比
    bull_days = sum(1 for r in records if r.regime == "bull")
    bear_days = sum(1 for r in records if r.regime == "bear")
    total = len(records)
    print(f"\n  市场状态分布:")
    print(f"    牛市: {bull_days}/{total} ({bull_days/total*100:.1f}%)")
    print(f"    熊市: {bear_days}/{total} ({bear_days/total*100:.1f}%)")

    # 交易统计
    trades = engine.trades
    print(f"\n  交易统计:")
    print(f"    总交易次数: {len(trades)}")
    buy_cnt = len([t for t in trades if t["action"] == "买入"])
    sell_cnt = len([t for t in trades if t["action"] in ("调出", "止损")])
    print(f"    买入: {buy_cnt} | 卖出: {sell_cnt}")
    stop_cnt = len([t for t in trades if t["action"] == "止损"])
    print(f"    其中止损: {stop_cnt} 笔")

    run_elapsed = pd.Timestamp.now() - run_start
    print(f"\n  ⏱ 运行时间: {run_elapsed.total_seconds():.1f} 秒")

    # 导出
    if args.output:
        export_results(records, trades, args.output)

    print(f"\n✅ 回测完成")


if __name__ == "__main__":
    main()
