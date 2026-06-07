#!/usr/bin/env python3
"""
十五五最新行业ETF策略 — 独立回测入口
=====================================
数据源：本地 data_storage/ 或 Tushare Pro
原平台：聚宽（JQData）
改造目标：完全脱离聚宽，本地可运行

用法:
    python main.py                               # 默认 2021-2025（本地数据）
    python main.py --start 20230101              # 自定义起始
    python main.py --end   20241231              # 自定义结束
    python main.py --output ./results            # 导出CSV
    python main.py --remote                      # 使用 Tushare API 拉取（需联网）
    python main.py --mx                          # 使用 mx-data 东方财富API（需联网）
    python main.py --debug                       # 显示详细日志

安装依赖:
    pip install tushare pandas numpy scipy
"""

import argparse
import logging
import sys
import os
from datetime import datetime

# 将项目根目录加入 sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import TUSHARE_TOKEN, ETF_CODES, ETF_POOL, STRATEGY_PARAMS
from data.fetchers import TushareDataFetcher, LocalCsvDataFetcher, MxDataFetcher
from backtest.engine import RotationEngine, calc_performance, print_performance


def parse_args():
    parser = argparse.ArgumentParser(
        description="十五五最新行业ETF轮动策略回测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", default="20210101",
                        help="回测起始日期 YYYYMMDD (默认 20210101)")
    parser.add_argument("--end", default="20260604",
                        help="回测结束日期 YYYYMMDD (默认今天)")
    parser.add_argument("--output", default=None,
                        help="结果导出目录（可选），将生成 trades.csv 和 equity.csv")
    parser.add_argument("--remote", action="store_true",
                        help="使用 Tushare API 远程拉取（默认用本地CSV）")
    parser.add_argument("--mx", action="store_true",
                        help="使用 mx-data（东方财富妙想API）作为数据源")
    parser.add_argument("--refresh", action="store_true",
                        help="强制刷新 Tushare 数据缓存（仅 --remote 时有效）")
    parser.add_argument("--debug", action="store_true",
                        help="启用 debug 日志")
    return parser.parse_args()


def setup_logging(debug: bool):
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def export_results(records, trades, output_dir: str):
    """将回测结果导出为 CSV。"""
    os.makedirs(output_dir, exist_ok=True)

    # 净值曲线
    eq_path = os.path.join(output_dir, "equity.csv")
    with open(eq_path, "w", encoding="utf-8") as f:
        f.write("date,total_value,cash,holdings\n")
        for r in records:
            codes = ";".join(f"{c[0]}:{c[1]}股@{c[2]}" for c in r.holdings)
            f.write(f"{r.date},{r.total_value},{r.cash},{codes}\n")
    print(f"  净值曲线 → {eq_path}")

    # 交易记录
    if trades:
        tr_path = os.path.join(output_dir, "trades.csv")
        import csv
        with open(tr_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["date", "code", "action",
                                                    "shares", "price", "value"])
            writer.writeheader()
            writer.writerows(trades)
        print(f"  交易记录 → {tr_path}")


def main():
    args = parse_args()
    setup_logging(args.debug)

    print(f"{'=' * 50}")
    print(f"  十五五最新行业ETF 轮动策略 — 回测")
    print(f"{'=' * 50}")
    print(f"  ETF池: {len(ETF_CODES)} 只标的")
    print(f"  区间:   {args.start} → {args.end}")

    # ── 1. 数据加载 ──
    if args.remote:
        print(f"\n[1/3] 使用Tushare API远程拉取全量数据...")
        fetcher = TushareDataFetcher(TUSHARE_TOKEN)
        fetcher.fetch_all(ETF_CODES, args.start, args.end, force_refresh=args.refresh)
    elif args.mx:
        print(f"\n[1/3] 使用mx-data（东方财富妙想API）加载数据...")
        fetcher = MxDataFetcher()
        fetcher.fetch_all(ETF_CODES, args.start, args.end)
    else:
        print(f"\n[1/3] 加载本地CSV数据 + Tushare增量补齐...")
        fetcher = LocalCsvDataFetcher()
        fetcher.fetch_all(ETF_CODES, args.start, args.end)
        # 用 Tushare 补齐缺失的最近数据
        if fetcher._daily_cache:
            fetcher.extend_from_tushare(TUSHARE_TOKEN, args.end)

    if not fetcher.get_trading_days():
        print("\n  ❌ 未获取到任何数据，请检查本地 data_storage/ 目录或网络")
        sys.exit(1)

    # ── 2. 策略回测 ──
    print(f"\n[2/3] 运行策略回测...")
    engine = RotationEngine(fetcher)
    records = engine.run(args.start, args.end)

    if not records:
        print("\n  ❌ 回测未产生净值记录")
        sys.exit(1)

    # ── 3. 绩效分析与输出 ──
    print(f"\n[3/3] 计算绩效...")
    perf = calc_performance(records)
    print_performance(perf)

    if args.output:
        export_results(records, engine.trades, args.output)

    # ETF池一览
    print(f"\n持仓标的对照:")
    name_map = {c: n for c, n in ETF_POOL}
    for code in ETF_CODES:
        name = name_map.get(code, "")
        print(f"  {code:>12s}  {name}")

    print("\n✅ 回测完成")


if __name__ == "__main__":
    main()
