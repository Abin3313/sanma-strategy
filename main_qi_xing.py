

#!/usr/bin/env python3
"""
七星高照 ETF 轮动策略 — 本地回测入口
======================================
移植自聚宽原版七星高照 V1.6

ETF池: 7只跨资产（黄金/豆粕/原油/白银/纳指/创业板/城投债）
策略:  动量轮动 + 短期动量过滤 + 放量过滤 + 固定止损 + 防御模式
持仓:  1只（动量最强）+ 防御模式（无标的时转入货币基金）

用法:
    python main_qi_xing.py                        # 默认本地数据
    python main_qi_xing.py --start 20230101        # 自定义起始
    python main_qi_xing.py --remote                # Tushare API
    python main_qi_xing.py --mx                    # mx-data API
    python main_qi_xing.py --output ./results      # 导出CSV
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import TUSHARE_TOKEN
from data.fetchers import TushareDataFetcher, LocalCsvDataFetcher, MxDataFetcher
from strategies.qi_xing_config import (
    QI_XING_CODES,
    QI_XING_POOL,
    QI_XING_PARAMS,
    QI_XING_BACKTEST,
    DEFENSIVE_ETF,
    DEFENSIVE_NAME,
)
from backtest.qi_xing_engine import QiXingEngine, calc_performance, print_performance, get_qi_xing_name_map


def parse_args():
    parser = argparse.ArgumentParser(
        description="七星高照 ETF 轮动策略回测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--start", default="20210101",
                        help="回测起始日期 YYYYMMDD (默认 20210101)")
    parser.add_argument("--end", default="20260604",
                        help="回测结束日期 YYYYMMDD")
    parser.add_argument("--output", default=None,
                        help="结果导出目录")
    parser.add_argument("--remote", action="store_true",
                        help="使用 Tushare API")
    parser.add_argument("--mx", action="store_true",
                        help="使用 mx-data 东方财富API")
    parser.add_argument("--refresh", action="store_true",
                        help="强制刷新 Tushare 缓存")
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
    """导出回测结果CSV。"""
    os.makedirs(output_dir, exist_ok=True)

    eq_path = os.path.join(output_dir, "equity.csv")
    with open(eq_path, "w", encoding="utf-8") as f:
        f.write("date,total_value,cash,holdings\n")
        for r in records:
            codes = ";".join(f"{c[0]}:{c[1]}股@{c[2]}" for c in r.holdings)
            f.write(f"{r.date},{r.total_value},{r.cash},{codes}\n")
    print(f"  净值曲线 → {eq_path}")

    if trades:
        tr_path = os.path.join(output_dir, "trades.csv")
        import csv
        with open(tr_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "date", "code", "action", "shares", "price", "value"])
            writer.writeheader()
            writer.writerows(trades)
        print(f"  交易记录 → {tr_path}")


def main():
    args = parse_args()
    setup_logging(args.debug)

    print(f"{'=' * 50}")
    print(f"  七星高照 ETF 轮动策略 — 回测")
    print(f"{'=' * 50}")
    print(f"  ETF池: {len(QI_XING_CODES)} 只")
    print(f"  防御:  {DEFENSIVE_ETF} {DEFENSIVE_NAME}")
    print(f"  区间:  {args.start} → {args.end}")
    print(f"  模式:  {'远程Tushare' if args.remote else 'mx-data' if args.mx else '本地数据'}")

    # ── 1. 数据加载 ──
    if args.remote:
        print(f"\n[1/3] 使用 Tushare API 远程拉取...")
        fetcher = TushareDataFetcher(TUSHARE_TOKEN)
        fetcher.fetch_all(QI_XING_CODES + [DEFENSIVE_ETF],
                          args.start, args.end, force_refresh=args.refresh)
    elif args.mx:
        print(f"\n[1/3] 使用 mx-data 加载...")
        fetcher = MxDataFetcher()
        fetcher.fetch_all(QI_XING_CODES + [DEFENSIVE_ETF],
                          args.start, args.end)
    else:
        print(f"\n[1/3] 加载本地数据 + Tushare 补齐...")
        fetcher = LocalCsvDataFetcher()
        fetcher.fetch_all(QI_XING_CODES + [DEFENSIVE_ETF],
                          args.start, args.end)
        if fetcher._daily_cache:
            fetcher.extend_from_tushare(TUSHARE_TOKEN, args.end)

    if not fetcher.get_trading_days():
        print("\n  ❌ 未获取到数据")
        sys.exit(1)

    # ── 2. 策略回测 ──
    print(f"\n[2/3] 运行七星高照策略回测...")
    engine = QiXingEngine(fetcher)
    records = engine.run(args.start, args.end)

    if not records:
        print("\n  ❌ 回测未产生净值记录")
        sys.exit(1)

    # ── 3. 绩效分析 ──
    print(f"\n[3/3] 绩效计算...")
    perf = calc_performance(records)
    print_performance(perf)

    if args.output:
        export_results(records, engine.trades, args.output)

    # ETF池
    print(f"\n标的对照:")
    name_map = get_qi_xing_name_map()
    for code in QI_XING_CODES:
        print(f"  {code:>12s}  {name_map.get(code, '')}")
    print(f"  {DEFENSIVE_ETF:>12s}  {DEFENSIVE_NAME} (防御)")

    # 分资产类别统计
    categories = {
        "商品": ["518880.SH", "159985.SZ", "501018.SH", "161226.SZ"],
        "境外": ["513100.SH"],
        "A股":  ["159915.SZ"],
        "固收": ["511220.SH"],
    }
    print(f"\n资产配置分类:")
    for cat, codes in categories.items():
        held_in_recent = set()
        for r in records[-20:]:
            if r.holdings:
                held_in_recent.add(r.holdings[0][0])
        count = sum(1 for c in codes if c in held_in_recent)
        print(f"  {cat}: {len(codes)}只")

    print(f"\n✅ 回测完成")


if __name__ == "__main__":
    main()
