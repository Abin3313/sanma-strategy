"""
三马策略 — 本地回测引擎
======================
移植自聚宽原版"三马策略"，含三个子策略：
  1. 小市值策略（每周调仓，35%资金）
  2. 白马攻防策略（每月调仓，30%资金）
  3. ETF轮动策略（每日调仓，35%资金）

数据源：StockDataFetcher（个股）+ LocalCsvDataFetcher（ETF）
"""

import math
import copy
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

from data.fetchers import LocalCsvDataFetcher
from config.config import TUSHARE_TOKEN, BACKTEST_PARAMS

logger = logging.getLogger("three_horse")


# ════════════════════════════════════════════════════════════════
# 三马策略 ETF 池（聚宽原版）
# ════════════════════════════════════════════════════════════════

ETF_POOL_SANMA = [
    "518880.SH",   # 黄金ETF
    "513520.SH",   # 日经ETF
    "513100.SH",   # 纳指100
    "513020.SH",   # 港股科技
    "510180.SH",   # 上证180
    "511090.SH",   # 30年国债ETF
    "588120.SH",   # 科创板
    "159915.SZ",   # 创业板
    "501018.SH",   # 南方原油
    "159980.SZ",   # 有色ETF
    "159985.SZ",   # 豆粕ETF
]

ETF_NAME_MAP = {
    "518880.SH": "黄金ETF", "513520.SH": "日经ETF", "513100.SH": "纳指100",
    "513020.SH": "港股科技", "510180.SH": "上证180", "511090.SH": "30年国债ETF",
    "588120.SH": "科创板", "159915.SZ": "创业板", "501018.SH": "南方原油",
    "159980.SZ": "有色ETF", "159985.SZ": "豆粕ETF",
}

# 中小板指代码（聚宽格式）
INDEX_SME = "399101.XSHE"   # 中小板指
INDEX_HS300 = "000300.XSHG"  # 沪深300


# ════════════════════════════════════════════════════════════════
# 净值记录
# ════════════════════════════════════════════════════════════════

class DailyRecord:
    """每日持仓和净值快照（含各子策略明细）。"""
    def __init__(self, date: str, total_value: float, cash: float,
                 holdings: List[Tuple[str, int, float, int]],
                 sub_values: Dict[int, float] = None,
                 sub_pnl: Dict[int, float] = None):
        self.date = date
        self.total_value = total_value
        self.cash = cash
        self.holdings = holdings  # [(code, shares, price, strategy_id)]
        self.sub_values = sub_values or {}   # 各子策略持仓市值
        self.sub_pnl = sub_pnl or {}         # 各子策略累计盈亏


# ════════════════════════════════════════════════════════════════
# 组合管理
# ════════════════════════════════════════════════════════════════

class ThreeHorsePortfolio:
    """
    三策略组合管理，模拟聚宽 portfolio。
    跟踪总现金 + 各策略持仓。
    """

    STRATEGY_NAMES = {1: "小市值", 2: "白马", 3: "ETF"}

    def __init__(self, initial_cash: float, proportions: List[float],
                 commission_rate: float = 0.0003,
                 tax_rate: float = 0.001,
                 slippage: float = 0.0002):
        self.initial_cash = initial_cash
        self.proportions = proportions  # [0.35, 0.30, 0.35]
        self.commission_rate = commission_rate
        self.tax_rate = tax_rate
        self.slippage = slippage

        self.cash = initial_cash

        # {ts_code: {"shares": int, "cost": float, "strategy_id": int}}
        self._positions: Dict[str, Dict] = {}

        # 记录各策略初始资金（用于计算收益率）
        self.strategy_initial = {
            i + 1: initial_cash * proportions[i] for i in range(3)
        }
        # 记录各策略当前累计盈亏（含浮盈）
        self.strategy_pl = {1: 0.0, 2: 0.0, 3: 0.0}

    @property
    def positions(self) -> Dict[str, Dict]:
        return self._positions

    def get_total_value(self, price_func) -> float:
        """计算总资产 = 现金 + 所有持仓市值。"""
        pos_value = 0.0
        for code, pos in self._positions.items():
            p = price_func(code)
            if p is not None:
                pos_value += pos["shares"] * p
        return round(self.cash + pos_value, 2)

    def get_strategy_value(self, strategy_id: int, price_func) -> float:
        """计算指定策略的持仓市值。"""
        value = 0.0
        for code, pos in self._positions.items():
            if pos["strategy_id"] == strategy_id:
                p = price_func(code)
                if p is not None:
                    value += pos["shares"] * p
        return value

    def get_strategy_available_cash(self, strategy_id: int,
                                    total_value: float) -> float:
        """
        计算指定策略当前可用资金。
        基于总资产 × 策略比例 - 策略已有持仓市值。
        """
        strategy_target = total_value * self.proportions[strategy_id - 1]
        current_value = 0.0
        for code, pos in self._positions.items():
            if pos["strategy_id"] == strategy_id:
                current_value += pos["shares"] * pos["cost"]
        return max(0, strategy_target - current_value)

    def get_strategy_position_count(self, strategy_id: int) -> int:
        return sum(1 for p in self._positions.values()
                   if p["strategy_id"] == strategy_id)

    def get_strategy_holdings(self, strategy_id: int) -> List[str]:
        return [c for c, p in self._positions.items()
                if p["strategy_id"] == strategy_id]

    def execute_order(self, code: str, shares: int, price: float,
                      strategy_id: int = None) -> bool:
        """
        执行下单。
        shares > 0 → 买入；shares < 0 → 卖出。
        若为卖出且有 strategy_id，记录盈亏到该策略。
        """
        if shares == 0:
            return False

        trade_value = abs(shares) * price
        commission = trade_value * self.commission_rate
        tax = trade_value * self.tax_rate if shares < 0 else 0.0

        if shares > 0:  # 买入
            total_cost = trade_value + commission
            if self.cash < total_cost:
                return False
            self.cash -= total_cost
            if code in self._positions:
                old = self._positions[code]
                new_shares = old["shares"] + shares
                new_cost = (old["shares"] * old["cost"] + trade_value) / new_shares
                old["shares"] = new_shares
                old["cost"] = new_cost
            else:
                self._positions[code] = {
                    "shares": shares, "cost": price,
                    "strategy_id": strategy_id or 1
                }
        else:  # 卖出
            shares_abs = -shares
            if code not in self._positions:
                return False
            pos = self._positions[code]
            if pos["shares"] < shares_abs:
                return False
            pos["shares"] -= shares_abs
            sold_cost = shares_abs * pos["cost"]
            actual_revenue = trade_value - commission - tax
            self.cash += actual_revenue

            # 记录盈亏到对应策略
            sid = pos.get("strategy_id", strategy_id or 1)
            pnl = actual_revenue - sold_cost
            self.strategy_pl[sid] += pnl

            if pos["shares"] == 0:
                del self._positions[code]

        return True

    def reset(self):
        self.cash = self.initial_cash
        self._positions.clear()
        self.strategy_pl = {1: 0.0, 2: 0.0, 3: 0.0}


# ════════════════════════════════════════════════════════════════
# 三马策略引擎
# ════════════════════════════════════════════════════════════════

class ThreeHorseEngine:
    """
    三马策略主引擎。
    同时运行三个子策略，共用资金池但按比例分配。
    """

    def __init__(self, stock_fetcher, etf_fetcher=None, **kwargs):
        """
        stock_fetcher: StockDataFetcher 实例（个股+财务+指数）
        etf_fetcher: 可选的 ETF 数据获取器（默认使用 stock_fetcher）
        """
        self.sf = stock_fetcher
        self.ef = etf_fetcher or stock_fetcher

        # 回测参数
        self.initial_cash = kwargs.get("initial_cash", 500000)
        self.proportions = kwargs.get("proportions", [0.35, 0.30, 0.35])

        # 组合管理
        self.portfolio = ThreeHorsePortfolio(
            initial_cash=self.initial_cash,
            proportions=self.proportions,
        )

        # 策略参数
        self.params = {
            # 小市值
            "pass_months": [1, 4],
            "stock_num_1": 5,
            "up_price": 20.0,
            "min_mv": 5.0,    # 亿
            "max_mv": 50.0,   # 亿
            # 白马
            "stock_num_2": 5,
            "roe_weight": 10,
            "roa_weight": 6,
            # ETF
            "m_days": 25,
            "m_score": 4.5,
            "etf_count": 1,
            # 止损
            "stop_loss": 0.12,
            "take_profit": 2.0,
        }

        # 运行时状态
        self._target_stocks: Dict[int, List[str]] = {1: [], 2: [], 3: []}
        self._yesterday_limit_up: List[str] = []
        self._limit_up_stocks: List[str] = []
        self._market_temperature = "warm"
        self._sme_candidates: List[str] = []
        self._hs300_candidates: List[str] = []

        # 交易记录
        self.trades: List[dict] = []
        # 净值记录
        self.daily_records: List[DailyRecord] = []

    # ── 统一价格查询（同时检查 ETF 和个股数据源） ──
    def _get_price(self, code: str, date: str) -> Optional[float]:
        """统一价格查询：先查 ETF fetcher，再查 stock fetcher。"""
        p = self.ef.get_price(code, date)
        if p is not None:
            return p
        return self.sf.get_price(code, date)

    # ════════════════════════════════════════════════════════════
    # 运行入口
    # ════════════════════════════════════════════════════════════

    def run(self, start_date: str, end_date: str,
            etf_codes: List[str] = None) -> List[DailyRecord]:
        """
        执行完整回测。

        Args:
            start_date: 起始日期 YYYYMMDD
            end_date: 结束日期 YYYYMMDD
            etf_codes: 可选 ETF 代码列表（默认使用 ETF_POOL_SANMA）
        """
        etf_codes = etf_codes or ETF_POOL_SANMA
        trading_days = self.sf.get_trading_days()
        days = [d for d in trading_days if start_date <= d <= end_date]
        if not days:
            logger.warning("回测区间内无交易日")
            return []

        logger.info(f"三马策略回测: {days[0]} → {days[-1]}, {len(days)} 个交易日")

        # 预加载指数成分股
        logger.info("预加载指数成分股...")
        self._sme_candidates = self.sf.fetch_index_constituents(INDEX_SME)
        self._hs300_candidates = self.sf.fetch_index_constituents(INDEX_HS300)

        # 预获取 PB/市值数据（只获取每月的第一个交易日 + 关键调仓日）
        rebalance_dates = set()
        for i, d in enumerate(days):
            if i == 0 or d[:6] != days[i-1][:6]:  # 月初
                rebalance_dates.add(d)
            if i == 0:  # 起始日
                rebalance_dates.add(d)
        logger.info(f"预获取 {len(rebalance_dates)} 天的 PB/市值数据...")
        for d in sorted(rebalance_dates):
            self.sf.fetch_pb_mv(d)

        for idx, date in enumerate(days):
            logger.debug(f"[{date}] 处理中...")

            # ── 日常风控 ──
            self._run_stop_loss(date, idx)
            self._update_limit_up_info(date)

            # ── 检查昨日涨停股 ──
            self._check_limit_up_opened(date)

            # ── ETF 轮动（每日） ──
            self._run_etf_strategy(date, etf_codes)

            # ── 小市值策略（每周初） ──
            if self._is_week_start(idx, days, date):
                self._run_small_cap_strategy(date)

            # ── 白马策略（每月初） ──
            if self._is_month_start(idx, days, date):
                self._run_white_horse_strategy(date)

            # ── 日终快照 ──
            self._snapshot(date)

        logger.info(f"回测完成: {len(self.daily_records)} 条净值记录, "
                    f"{len(self.trades)} 笔交易")
        return self.daily_records

    # ════════════════════════════════════════════════════════════
    # 日期判断
    # ════════════════════════════════════════════════════════════

    @staticmethod
    def _is_week_start(idx: int, days: List[str], date: str) -> bool:
        """判断是否为周初（周一或第一个交易日）。"""
        if idx == 0:
            return True
        prev_date = days[idx - 1]
        # 如果上一个交易日不在同一周
        cur_dt = datetime.strptime(date, "%Y%m%d")
        prev_dt = datetime.strptime(prev_date, "%Y%m%d")
        return cur_dt.isoweekday() < prev_dt.isoweekday()

    @staticmethod
    def _is_month_start(idx: int, days: List[str], date: str) -> bool:
        """判断是否为月初。"""
        if idx == 0:
            return True
        return date[6:] == "01" or date[:6] != days[idx - 1][:6]

    # ════════════════════════════════════════════════════════════
    # 小市值策略
    # ════════════════════════════════════════════════════════════

    def _should_trade_small_cap(self, date: str) -> bool:
        """判断小市值策略是否应该交易（择时信号）。"""
        month = int(date[4:6])
        day = int(date[6:8])
        if month in self.params["pass_months"]:
            return False
        if month in [3, 12] and day >= 16:
            return False
        return True

    def _run_small_cap_strategy(self, date: str):
        """小市值策略：选股 + 调仓。"""
        if not self._should_trade_small_cap(date):
            # 空仓月份，清仓
            for code in self.portfolio.get_strategy_holdings(1):
                self._sell(code, date, strategy_id=1)
            logger.info(f"[{date}] 小市值: 空仓月份")
            return

        # 选股
        selected = self._select_small_cap_stocks(date)
        if not selected:
            logger.info(f"[{date}] 小市值: 未选出股票")
            return

        self._target_stocks[1] = selected
        logger.info(f"[{date}] 小市值目标: {selected}")

        current_holdings = self.portfolio.get_strategy_holdings(1)

        # 卖出不在目标列表且不是昨日涨停的
        sell_list = [s for s in current_holdings
                     if s not in selected and s not in self._yesterday_limit_up]
        for stock in sell_list:
            self._sell(stock, date, strategy_id=1)
            logger.info(f"[{date}] 小市值卖出: {stock}")

        # 买入新标的
        total_value = self.portfolio.get_total_value(
            lambda c: self._get_price(c, date) or 0)
        available = total_value * self.proportions[0]
        current_value = sum(
            self.portfolio.get_strategy_value(1,
                lambda c: self._get_price(c, date) or 0)
            for _ in [1]
        )
        cash_for_buy = max(0, available - current_value)

        buy_list = [s for s in selected if s not in current_holdings]
        if buy_list and cash_for_buy > 0:
            per_stock = cash_for_buy / len(buy_list)
            for stock in buy_list:
                price = self._get_price(stock, date)
                if price and price > 0:
                    shares = int(per_stock / price / 100) * 100
                    if shares > 0 and self.portfolio.execute_order(
                            stock, shares, price, strategy_id=1):
                        self._log_trade(date, stock, "买入", shares, price, 1)
                        logger.info(f"[{date}] 小市值买入: {stock} {shares}股@{price}")

    def _select_small_cap_stocks(self, date: str) -> List[str]:
        """
        小市值选股逻辑（对应原 xsz_get_stock_list）。
        """
        # 1. 从中小板指成分股开始
        pool = self._sme_candidates[:]

        # 2. 过滤次新股（上市<1年）
        pool = self.sf.filter_new_stock(pool, date, min_days=365)

        # 3. 过滤科创板/北交所（4/8/68开头）
        pool = [c for c in pool
                if not (c.startswith("4") or c.startswith("8")
                        or c.startswith("68"))]

        # 4. 过滤ST
        pool = self.sf.filter_st_stock(pool, date)

        # 5. 过滤停牌（简化：当天无数据视为停牌）
        pool = [c for c in pool if self._get_price(c, date) is not None]

        # 6. 过滤高价股（<=20元）
        pool = [c for c in pool
                if (c in self.portfolio.get_strategy_holdings(1)
                    or (self._get_price(c, date) or 999) <= self.params["up_price"])]

        # 7. 按流通市值升序取前200
        mv_data = []
        for c in pool:
            _, circ = self.sf.get_market_cap(c, date)
            if circ is not None and circ > 0:
                mv_data.append((c, circ))
        mv_data.sort(key=lambda x: x[1])
        pool = [c for c, _ in mv_data[:200]]

        # 8. 过滤涨停/跌停（持仓股除外）
        positions = self.portfolio.get_strategy_holdings(1)
        pool = self.sf.filter_limitup_limitdown(pool, date, positions)

        # 9. EPS > 0, 市值 5-50亿
        filtered = []
        for c in pool:
            fin = self.sf.get_financial_at(c, date)
            if fin is None:
                continue
            eps = fin.get("eps")
            total_mv, _ = self.sf.get_market_cap(c, date)
            if eps is None or eps <= 0:
                continue
            if total_mv is None or total_mv < self.params["min_mv"] or total_mv > self.params["max_mv"]:
                continue
            filtered.append((c, total_mv))

        # 按市值升序取前30
        filtered.sort(key=lambda x: x[1])
        candidates = [c for c, _ in filtered[:30]]

        # 10. 行业分散：每个申万二级行业取1只
        # 用 stock_yjbb_em 的行业分类
        selected = []
        industries_seen = set()
        price_func = lambda c: self._get_price(c, date) or 0

        for c in candidates:
            fin = self.sf.get_financial_at(c, date)
            industry = (fin or {}).get("industry", "未知")
            if industry not in industries_seen:
                # 检查价格
                if price_func(c) <= self.params["up_price"] or c in self.portfolio.get_strategy_holdings(1):
                    industries_seen.add(industry)
                    selected.append(c)
                    if len(selected) >= self.params["stock_num_1"]:
                        break

        return selected

    # ════════════════════════════════════════════════════════════
    # 白马攻防策略
    # ════════════════════════════════════════════════════════════

    def _run_white_horse_strategy(self, date: str):
        """白马攻防策略：市场温度判断 → 选股 → 调仓。"""
        # 市场温度
        self._calc_market_temperature(date)

        # 选股
        selected = self._select_white_horse_stocks(date)
        if not selected:
            logger.info(f"[{date}] 白马: 未选出股票")
            return

        self._target_stocks[2] = selected
        logger.info(f"[{date}] 白马目标: {selected}")

        current_holdings = self.portfolio.get_strategy_holdings(2)

        # 卖出不在目标列表的（涨停无法卖出的跳过）
        for stock in current_holdings:
            if stock not in selected:
                price = self._get_price(stock, date)
                if price and self._is_limit_up(stock, date):
                    continue
                self._sell(stock, date, strategy_id=2)
                logger.info(f"[{date}] 白马调出: {stock}")

        # 买入新标的
        total_value = self.portfolio.get_total_value(
            lambda c: self._get_price(c, date) or 0)
        target_value = total_value * self.proportions[1] / self.params["stock_num_2"]

        for stock in selected:
            if stock not in self.portfolio.get_strategy_holdings(2):
                if len(self.portfolio.get_strategy_holdings(2)) < self.params["stock_num_2"]:
                    price = self._get_price(stock, date)
                    if price and price > 0 and self.portfolio.cash >= target_value:
                        shares = int(target_value / price / 100) * 100
                        if shares > 0 and self.portfolio.execute_order(
                                stock, shares, price, strategy_id=2):
                            self._log_trade(date, stock, "买入", shares, price, 2)
                            logger.info(f"[{date}] 白马买入: {stock} {shares}股@{price}")

    def _calc_market_temperature(self, date: str):
        """计算市场温度（基于沪深300近220日位置）。"""
        df = self.sf.get_history("000300.SH", 220, date)
        if df is None or len(df) < 60:
            self._market_temperature = "warm"
            return

        closes = df["close"].values.astype(float)
        # 近5日均值在历史区间中的位置
        recent5 = np.mean(closes[-5:])
        hist_min = np.min(closes)
        hist_max = np.max(closes)
        height = (recent5 - hist_min) / (hist_max - hist_min) if hist_max > hist_min else 0.5

        if height < 0.20:
            self._market_temperature = "cold"
        elif height > 0.90:
            self._market_temperature = "hot"
        elif max(closes[-60:]) / np.min(closes) > 1.20:
            self._market_temperature = "warm"
        else:
            self._market_temperature = "warm"

        logger.info(f"[{date}] 市场温度: {self._market_temperature} "
                    f"(位置={height:.2f})")

    def _select_white_horse_stocks(self, date: str) -> List[str]:
        """
        白马选股（对应原 bm_before_market_open + moment_rank）。
        """
        # 沪深300成分股作为股票池
        pool = self._hs300_candidates[:]

        # 过滤创业板、ST、停牌、涨停开盘、跌停开盘
        def is_untradeable(code):
            current_price = self._get_price(code, date)
            if current_price is None:
                return True
            # ST
            if code not in [c for c in pool]:  # will be checked via filter_st
                pass
            # 高价
            if current_price > 50:
                return True
            return False

        pool = [c for c in pool if not is_untradeable(c)]
        pool = self.sf.filter_st_stock(pool, date)

        # 获取财务和估值数据
        stock_data = []
        for c in pool:
            fin = self.sf.get_financial_at(c, date)
            if fin is None:
                continue
            pb = self.sf.get_pb(c, date)
            if pb is None or pb <= 0:
                continue

            roe = fin.get("roe")
            eps = fin.get("eps")
            ocfps = fin.get("ocfps")
            netprofit_yoy = fin.get("netprofit_yoy")
            bps = fin.get("bps")
            net_profit = fin.get("net_profit")

            if roe is None or eps is None:
                continue
            if net_profit is None or net_profit <= 0:
                continue

            stock_data.append({
                "code": c, "pb": pb, "roe": roe, "eps": eps,
                "ocfps": ocfps or 0, "netprofit_yoy": netprofit_yoy or 0,
                "net_profit": net_profit, "bps": bps or 0,
                "price": self._get_price(c, date) or 0,
            })

        if not stock_data:
            return []

        # 根据市场温度筛选
        temp = self._market_temperature
        if temp == "cold":
            candidates = [s for s in stock_data
                          if s["pb"] < 1
                          and s["ocfps"] > 0
                          and s["net_profit"] > 0
                          and (s["ocfps"] / s["eps"] > 2.0 if s["eps"] > 0 else False)
                          and s["roe"] > 0.015  # inc_return > 1.5%
                          and s["netprofit_yoy"] > -0.15]
            sort_key = lambda s: (s.get("bps", 0) / s["pb"]) if s["pb"] > 0 else 0
        elif temp == "warm":
            candidates = [s for s in stock_data
                          if s["pb"] < 1
                          and s["ocfps"] > 0
                          and s["net_profit"] > 0
                          and (s["ocfps"] / s["eps"] > 1.0 if s["eps"] > 0 else False)
                          and s["roe"] > 0.02
                          and s["netprofit_yoy"] > 0]
            sort_key = lambda s: (s.get("bps", 0) / s["pb"]) if s["pb"] > 0 else 0
        else:  # hot
            candidates = [s for s in stock_data
                          if s["pb"] > 3
                          and s["ocfps"] > 0
                          and s["net_profit"] > 0
                          and (s["ocfps"] / s["eps"] > 0.5 if s["eps"] > 0 else False)
                          and s["roe"] > 0.03
                          and s["netprofit_yoy"] > 0.20]
            sort_key = lambda s: s.get("bps", 0)

        # 按 ROA/PB 排序（实际用 BPS/PB ≈ ROA近似）
        candidates.sort(key=sort_key, reverse=True)
        top_codes = [s["code"] for s in candidates[:50]]

        # 动量过滤（moment_rank）
        filtered = self._moment_rank_filter(top_codes, 25, -1.0, 10.5, date)
        final = [c for c in top_codes if c in filtered]

        return final[:self.params["stock_num_2"]]

    def _moment_rank_filter(self, stock_pool: List[str], days: int,
                             ll: float, hh: float,
                             date: str) -> List[str]:
        """
        动量趋势过滤（对应原 moment_rank）。
        对个股近 days 天收盘价取对数加权线性回归，
        计算年化收益率×R² 作为动量得分，过滤得分在 [ll, hh] 之外的股票。
        """
        def calc_momentum(code):
            df = self.sf.get_history(code, days, date)
            if df is None or len(df) < 5:
                return None
            y = np.log(df["close"].values.astype(float))
            n = len(y)
            x = np.arange(n)
            w = np.linspace(1, 2, n)
            try:
                slope, intercept = np.polyfit(x, y, 1, w=w)
            except Exception:
                return None
            annual_ret = math.exp(slope * 250) - 1
            residuals = y - (slope * x + intercept)
            ss_res = np.sum(w * residuals ** 2)
            ss_tot = np.sum(w * (y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            return annual_ret * r2 * 100  # 缩放

        scores = []
        for code in stock_pool:
            score = calc_momentum(code)
            if score is not None:
                scores.append((code, score))

        if not scores:
            return []

        scores.sort(key=lambda x: x[1], reverse=True)
        filtered = [c for c, s in scores if ll < s < hh]
        return filtered

    # ════════════════════════════════════════════════════════════
    # ETF 轮动策略
    # ════════════════════════════════════════════════════════════

    def _run_etf_strategy(self, date: str, etf_codes: List[str]):
        """ETF轮动策略（每日执行）。"""
        ranked = self._rank_etfs(etf_codes, date)
        if not ranked:
            return

        best_etf = ranked[0]
        current_holdings = self.portfolio.get_strategy_holdings(3)
        current_etf = current_holdings[0] if current_holdings else None
        total_value = self.portfolio.get_total_value(
            lambda c: self._etf_price(c, date) or 0)
        strategy_cash = total_value * self.proportions[2]

        # 需要调仓
        if current_etf and current_etf != best_etf:
            self._sell(current_etf, date, strategy_id=3)
            price = self._etf_price(best_etf, date)
            if price and price > 0 and strategy_cash > 0:
                shares = int(strategy_cash / price / 100) * 100
                if shares > 0 and self.portfolio.execute_order(
                        best_etf, shares, price, strategy_id=3):
                    self._log_trade(date, best_etf, "买入", shares, price, 3)
                    logger.info(f"[{date}] ETF调仓: {current_etf} -> {best_etf}")

        # 首次建仓
        elif not current_etf and strategy_cash > 0:
            price = self._etf_price(best_etf, date)
            if price and price > 0:
                shares = int(strategy_cash / price / 100) * 100
                if shares > 0 and self.portfolio.execute_order(
                        best_etf, shares, price, strategy_id=3):
                    self._log_trade(date, best_etf, "买入", shares, price, 3)
                    logger.info(f"[{date}] ETF建仓: {best_etf}")

    def _rank_etfs(self, etf_codes: List[str], date: str) -> List[str]:
        """ETF 动量排序（对应原 get_etf_rank）。"""
        scores = []
        for etf in etf_codes:
            df = self.ef.get_history(etf, self.params["m_days"] + 3, date)
            if df is None or len(df) < self.params["m_days"] + 1:
                continue

            close_vals = df["close"].values.astype(float)
            current_price = self._etf_price(etf, date)
            if current_price is None:
                continue

            prices = np.append(close_vals[-self.params["m_days"]:], current_price)
            if len(prices) < 5:
                continue

            y = np.log(prices)
            x = np.arange(len(y))
            w = np.linspace(1, 2, len(y))

            try:
                slope, intercept = np.polyfit(x, y, 1, w=w)
            except Exception:
                continue
            annual_ret = math.exp(slope * 250) - 1
            ss_res = np.sum(w * (y - (slope * x + intercept)) ** 2)
            ss_tot = np.sum(w * (y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            score = annual_ret * r2

            # 近3日跌幅超5% → 淘汰
            if len(prices) >= 4:
                ratios = [prices[-1] / prices[-2],
                          prices[-2] / prices[-3],
                          prices[-3] / prices[-4]]
                if min(ratios) < 0.95:
                    score = 0

            logger.debug(f"  ETF {etf}: score={score:.4f}")
            scores.append((etf, score))

        # 过滤得分在 (0, m_score) 之间
        m_score = self.params["m_score"]
        valid = [(c, s) for c, s in scores if 0 < s < m_score]
        valid.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in valid[:self.params["etf_count"]]]

    def _etf_price(self, code: str, date: str) -> Optional[float]:
        """获取 ETF 价格（兼容旧调用）。"""
        return self._get_price(code, date)

    # ════════════════════════════════════════════════════════════
    # 风控函数
    # ════════════════════════════════════════════════════════════

    def _run_stop_loss(self, date: str, idx: int):
        """
        止盈止损检查（对应原 sell_stocks）。
        - 盈利 100% 止盈
        - 亏损 > 12% 止损
        """
        hold_codes = list(self.portfolio._positions.keys())
        for code in hold_codes:
            pos = self.portfolio._positions[code]
            price = self._get_price(code, date)
            if price is None or pos["shares"] == 0:
                continue

            # 成本价
            cost = pos["cost"]
            if cost <= 0:
                continue

            pnl_pct = (price - cost) / cost
            if pnl_pct >= self.params["take_profit"]:
                self._sell(code, date)
                logger.info(f"[{date}] 止盈卖出 {code} ({pnl_pct:.1%})")
            elif pnl_pct <= -self.params["stop_loss"]:
                self._sell(code, date)
                logger.info(f"[{date}] 止损卖出 {code} ({pnl_pct:.1%})")

    def _update_limit_up_info(self, date: str):
        """记录昨日涨停股（对应原 check_limit_up 前半部分）。"""
        hold_codes = self.portfolio.get_strategy_holdings(1)
        if not hold_codes:
            self._yesterday_limit_up = []
            return

        # 获取前一日涨停股票
        # 用最近两天的数据比较
        yesterday = self._prev_trading_day(date)
        if not yesterday:
            self._yesterday_limit_up = []
            return

        limit_up = []
        for code in hold_codes:
            y_df = self.sf.get_history(code, 1, yesterday)
            if y_df is None or y_df.empty:
                continue
            y_close = float(y_df["close"].iloc[-1])
            y_high = float(y_df["high"].iloc[-1])
            # 判断昨日是否涨停（收盘≈最高）
            if y_high > 0 and y_close >= y_high * 0.99:
                limit_up.append(code)

        self._yesterday_limit_up = limit_up

    def _prev_trading_day(self, date: str) -> Optional[str]:
        """获取前一个交易日。"""
        all_days = self.sf.get_trading_days()
        idx = all_days.index(date) if date in all_days else -1
        if idx > 0:
            return all_days[idx - 1]
        return None

    def _check_limit_up_opened(self, date: str):
        """
        检查昨日涨停股今日是否打开涨停（对应原 check_limit_up）。
        打开超 1% 则卖出。
        """
        for stock in self._yesterday_limit_up[:]:
            price = self._get_price(stock, date)
            if price is None:
                continue
            # 获取今日最高价
            df = self.sf.get_history(stock, 1, date)
            if df is None or df.empty:
                continue
            high = float(df["high"].iloc[-1])
            if high > 0 and price < high * 0.99:
                self._sell(stock, date)
                logger.info(f"[{date}] 涨停打开卖出 {stock} (现价{price}<{high*0.99:.2f})")

    @staticmethod
    def _is_limit_up(code: str, date: str) -> bool:
        """粗略判断是否涨停（简化）。"""
        return False  # 简化处理，精确判断需要前收盘价

    # ════════════════════════════════════════════════════════════
    # 交易工具
    # ════════════════════════════════════════════════════════════

    def _sell(self, code: str, date: str, strategy_id: int = None) -> bool:
        """卖出指定股票的全部仓位。"""
        pos = self.portfolio._positions.get(code)
        if pos is None or pos["shares"] == 0:
            return False

        sid = strategy_id or pos.get("strategy_id", 1)
        shares = pos["shares"]
        price = self._get_price(code, date)
        if price is None or price <= 0:
            return False

        if self.portfolio.execute_order(code, -shares, price, strategy_id=sid):
            self._log_trade(date, code, "卖出", shares, price, sid)
            return True
        return False

    def _log_trade(self, date: str, code: str, action: str,
                   shares: int, price: float, strategy_id: int):
        self.trades.append({
            "date": date,
            "code": code,
            "action": f"[{self.portfolio.STRATEGY_NAMES[strategy_id]}] {action}",
            "shares": shares,
            "price": round(price, 4),
            "value": round(shares * price, 2),
        })

    def _snapshot(self, date: str):
        """记录当日净值快照。"""
        price_func = lambda c: self._get_price(c, date) or 0
        total = self.portfolio.get_total_value(price_func)

        holdings = []
        for code, pos in self.portfolio._positions.items():
            p = price_func(code)
            if p:
                holdings.append((code, pos["shares"], round(p, 4),
                                 pos.get("strategy_id", 0)))

        sub_values = {i: self.portfolio.get_strategy_value(i, price_func)
                      for i in range(1, 4)}

        record = DailyRecord(
            date=date,
            total_value=round(total, 2),
            cash=round(self.portfolio.cash, 2),
            holdings=holdings,
            sub_values=sub_values,
            sub_pnl=dict(self.portfolio.strategy_pl),
        )
        self.daily_records.append(record)


# ════════════════════════════════════════════════════════════════
# 绩效计算（复用 engine 模块的函数）
# ════════════════════════════════════════════════════════════════

def calc_performance(records: List[DailyRecord]) -> dict:
    """根据净值序列计算绩效指标。"""
    if len(records) < 2:
        return {"error": "数据不足"}

    values = [r.total_value for r in records]
    init_val = values[0]
    final_val = values[-1]
    total_return = (final_val / init_val) - 1

    start_dt = datetime.strptime(records[0].date, "%Y%m%d")
    end_dt = datetime.strptime(records[-1].date, "%Y%m%d")
    years = (end_dt - start_dt).days / 365.25
    annual_return = (final_val / init_val) ** (1 / years) - 1 if years > 0 else 0

    # 最大回撤
    peak = values[0]
    max_dd = 0.0
    max_dd_start = records[0].date
    max_dd_end = records[0].date
    dd_start = records[0].date

    for i, v in enumerate(values):
        if v > peak:
            peak = v
            dd_start = records[i].date
        dd = (peak - v) / peak
        if dd > max_dd:
            max_dd = dd
            max_dd_start = dd_start
            max_dd_end = records[i].date

    # 日收益率 → 夏普
    daily_ret = [values[i] / values[i - 1] - 1 for i in range(1, len(values))]
    dr_arr = np.array(daily_ret)
    sharpe = np.nan
    if len(dr_arr) > 0 and np.std(dr_arr) > 0:
        sharpe = np.mean(dr_arr) / np.std(dr_arr) * np.sqrt(242)

    wins = sum(1 for r in daily_ret if r > 0)
    win_rate = wins / len(daily_ret) if daily_ret else 0

    return {
        "start_date": records[0].date,
        "end_date": records[-1].date,
        "trading_days": len(records),
        "initial_value": init_val,
        "final_value": final_val,
        "total_return": total_return,
        "annual_return": annual_return,
        "max_drawdown": max_dd,
        "max_drawdown_period": f"{max_dd_start} ~ {max_dd_end}",
        "sharpe_ratio": round(sharpe, 3) if not np.isnan(sharpe) else "N/A",
        "win_rate": win_rate,
    }


def print_performance(perf: dict):
    """格式化输出绩效。"""
    if "error" in perf:
        print(f"\n  ⚠ {perf['error']}")
        return

    print(f"\n{'=' * 55}")
    print(f"  三马策略 — 回测绩效报告")
    print(f"{'=' * 55}")
    print(f"  回测区间:    {perf['start_date']} → {perf['end_date']}")
    print(f"  交易日数:    {perf['trading_days']}")
    print(f"  初始资金:    ¥{perf['initial_value']:>12,.2f}")
    print(f"  最终总值:    ¥{perf['final_value']:>12,.2f}")
    print(f"  ───────────────────────────────────────")
    print(f"  总收益率:    {perf['total_return']:>+11.2%}")
    print(f"  年化收益:    {perf['annual_return']:>+11.2%}")
    print(f"  最大回撤:    {perf['max_drawdown']:>11.2%}")
    print(f"  回撤区间:    {perf['max_drawdown_period']}")
    print(f"  夏普比率:    {perf.get('sharpe_ratio', 'N/A')}")
    print(f"  日胜率:      {perf['win_rate']:>11.2%}")
    print(f"{'=' * 55}")
