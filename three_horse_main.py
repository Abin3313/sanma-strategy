#!/usr/bin/env python3
"""
三马策略 — 本地回测入口
=====================
移植自聚宽原版"三马策略"（小市值+白马+ETF三策略复合）

数据源: 本地CSV + Tushare Pro + akshare

用法:
    python three_horse_main.py                        # 默认 2021-2025
    python three_horse_main.py --start 20210101       # 自定义起始
    python three_horse_main.py --end   20251231       # 自定义结束
    python three_horse_main.py --output ./results     # 导出CSV
    python three_horse_main.py --debug                # 详细日志
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.stock_fetchers import StockDataFetcher, TUSHARE_TOKEN
from data.fetchers import LocalCsvDataFetcher
from backtest.three_horse_engine import (
    ThreeHorseEngine, ETF_POOL_SANMA,
    calc_performance, print_performance
)
from config.config import ETF_CODES


def parse_args():
    parser = argparse.ArgumentParser(
        description="三马策略本地回测（小市值+白马+ETF三策略复合）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", default="20210101",
                        help="回测起始日期 YYYYMMDD (默认 20210101)")
    parser.add_argument("--end", default="20260604",
                        help="回测结束日期 YYYYMMDD (默认 20260604)")
    parser.add_argument("--output", default=None,
                        help="结果导出目录")
    parser.add_argument("--debug", action="store_true",
                        help="启用 debug 日志")
    parser.add_argument("--skip-financial", action="store_true",
                        help="跳过财务数据预加载（快速测试）")
    return parser.parse_args()


def setup_logging(debug: bool):
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def export_results(records, trades, output_dir: str):
    """导出回测结果 CSV。"""
    os.makedirs(output_dir, exist_ok=True)

    # 净值曲线
    eq_path = os.path.join(output_dir, "equity.csv")
    with open(eq_path, "w", encoding="utf-8") as f:
        f.write("date,total_value,cash,sub_small,sub_white,sub_etf,holdings\n")
        for r in records:
            codes = ";".join(
                f"{c[0]}:{c[1]}股@{c[2]}" for c in r.holdings)
            f.write(f"{r.date},{r.total_value},{r.cash},"
                    f"{r.sub_values.get(1,0)},{r.sub_values.get(2,0)},{r.sub_values.get(3,0)},"
                    f"{codes}\n")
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


def generate_quarter_dates(start_date: str, end_date: str) -> list:
    """生成回测期间的所有季度末日期列表。"""
    from calendar import monthrange
    quarters = []
    sy, ey = int(start_date[:4]), int(end_date[:4])
    for y in range(sy, ey + 1):
        for m in [3, 6, 9, 12]:
            _, last_day = monthrange(y, m)
            qd = f"{y}{m:02d}{last_day:02d}"
            if start_date <= qd <= end_date:
                quarters.append(qd)
    return quarters


def main():
    args = parse_args()
    setup_logging(args.debug)

    logger = logging.getLogger("main")

    print(f"{'=' * 55}")
    print(f"  三马策略 — 本地回测")
    print(f"  （小市值 + 白马攻防 + ETF 轮动）")
    print(f"{'=' * 55}")
    print(f"  初始资金:    ¥500,000")
    print(f"  资金分配:    35%小市值 + 30%白马 + 35%ETF")
    print(f"  回测区间:    {args.start} → {args.end}")
    print(f"  ETF池:       {len(ETF_POOL_SANMA)} 只")
    print()

    import pandas as pd
    import numpy as np

    # ══════════════════════════════════════════════════════════
    # 1. 数据加载
    # ══════════════════════════════════════════════════════════


    run_start = pd.Timestamp.now()

    # ── 1a. ETF数据 ──
    print("[1/4] 加载 ETF 数据...")
    etf_fetcher = LocalCsvDataFetcher()
    etf_fetcher.fetch_all(ETF_POOL_SANMA, args.start, args.end)
    try:
        etf_fetcher.extend_from_tushare(TUSHARE_TOKEN, args.end)
    except Exception:
        logger.warning("ETF数据 Tushare 补齐失败，使用本地数据继续")

    if not etf_fetcher.get_trading_days():
        print("\n  ❌ 未获取到 ETF 数据")
        sys.exit(1)
    print(f"  ETF交易日: {len(etf_fetcher.get_trading_days())} 天")

    # ── 1b. 个股数据 ──
    print("\n[2/4] 加载个股数据...")
    stock_fetcher = StockDataFetcher()

    # 获取指数成分股
    print("  获取沪深300成分股...")
    hs300_codes = stock_fetcher.fetch_index_constituents("000300.XSHG")
    print("  获取中小板指成分股...")
    sme_codes = stock_fetcher.fetch_index_constituents("399101.XSHE")

    # 合并去重
    all_stock_codes = list(set(hs300_codes + sme_codes))
    print(f"  合并去重后: {len(all_stock_codes)} 只股票")

    # 加载个股价格数据（从本地CSV）
    stock_fetcher.fetch_stock_prices(all_stock_codes, args.start, args.end)

    # ── 1c. 财务数据 ──
    if not args.skip_financial:
        print("\n[3/4] 加载财务数据...")
        quarter_dates = generate_quarter_dates(args.start, args.end)
        print(f"  需要获取 {len(quarter_dates)} 个季度数据")
        stock_fetcher.fetch_all_financials(quarter_dates)
    else:
        print("\n[3/4] 跳过财务数据（--skip-financial）")

    print(f"\n[4/4] 开始运行策略回测...")
    print()

    # ══════════════════════════════════════════════════════════
    # 2. 策略回测
    # ══════════════════════════════════════════════════════════

    engine = ThreeHorseEngine(
        stock_fetcher=stock_fetcher,
        etf_fetcher=etf_fetcher,
        initial_cash=500000,
        proportions=[0.35, 0.30, 0.35],
    )

    records = engine.run(args.start, args.end, etf_codes=ETF_POOL_SANMA)

    if not records:
        print("\n  ❌ 回测未产生净值记录")
        sys.exit(1)

    # ══════════════════════════════════════════════════════════
    # 3. 绩效分析
    # ══════════════════════════════════════════════════════════

    perf = calc_performance(records)
    print_performance(perf)

    # 各子策略收益
    init_value = records[0].total_value
    final = records[-1]
    final_total = final.total_value
    print(f"\n  各子策略期末持仓市值 (总资产¥{final_total:,.2f}):")
    for sid, name in [(1, "小市值"), (2, "白马"), (3, "ETF")]:
        val = final.sub_values.get(sid, 0)
        pct = val / final_total * 100 if final_total > 0 else 0
        print(f"    {name}: ¥{val:>10,.2f}  ({pct:.1f}%)")
    print(f"    现金:  ¥{final.cash:>10,.2f}  ({final.cash/final_total*100:.1f}%)")

    # 交易统计
    trades = engine.trades
    print(f"\n  交易统计:")
    print(f"    总交易次数: {len(trades)}")
    for sid, name in [(1, "小市值"), (2, "白马"), (3, "ETF")]:
        cnt = len([t for t in trades if f"[{name}]" in t["action"]])
        print(f"    {name}: {cnt} 笔")

    run_elapsed = pd.Timestamp.now() - run_start
    print(f"\n  ⏱ 运行时间: {run_elapsed.total_seconds():.1f} 秒")

    # ── 导出 ──
    if args.output:
        export_results(records, trades, args.output)

    print(f"\n✅ 回测完成")


if __name__ == "__main__":
    main()
