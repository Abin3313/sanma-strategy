"""
核心资产轮动策略 — 回测引擎
============================
将原始聚宽策略完整转换为基于 Tushare 数据的独立回测框架。

【与原版对比的改进】
 ① 修复 pd 未导入 → 显式 import
 ② 修复 etf_rotation_filter 遍历全池而非过滤池的 Bug
 ③ 删除重复定义的 filter_below_ma
 ④ 删除所有死代码（check_etf_rotation_holdings / filter_untradeable_stock 等）
 ⑤ 清理未使用的 import（scipy.linalg.inv, uuid）
 ⑥ 引入动量缓存，sell/buy 不重复计算
 ⑦ 修正 my_order / order_ 不必要的多层包装
"""

import math
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.config import STRATEGY_PARAMS, BACKTEST_PARAMS, ETF_CODES, SECTOR_MAP

logger = logging.getLogger("strategy")


# ====================================================================
# 净值记录
# ====================================================================
class DailyRecord:
    """每日持仓和净值快照"""
    def __init__(self, date: str, total_value: float, cash: float,
                 holdings: List[Tuple[str, int, float]], score_detail: Optional[Dict] = None):
        self.date = date
        self.total_value = total_value
        self.cash = cash
        self.holdings = holdings          # [(code, shares, price), ...]
        self.score_detail = score_detail  # {code: score} 动量评分详情


# ====================================================================
# 组合与订单管理
# ====================================================================
class Portfolio:
    """
    模拟聚宽 portfolio，管理现金与持仓。
    每次下单自动扣除/增加现金，不依赖外部结算。
    """
    def __init__(self, initial_cash: float, commission_rate: float,
                 tax_rate: float, slippage: float):
        self._cash = initial_cash
        self._initial_cash = initial_cash
        self.commission_rate = commission_rate
        self.tax_rate = tax_rate
        self.slippage = slippage

        # {code: {"shares": int, "cost": float}}
        self._positions: Dict[str, Dict] = {}
        # 移动止损：记录每只持仓的最高价（用于判断是否触发止损）
        self._peak_prices: Dict[str, float] = {}

    @property
    def cash(self) -> float:
        return round(self._cash, 2)

    @property
    def positions(self) -> Dict[str, Dict]:
        return self._positions

    def get_position_value(self, code: str, price: float) -> float:
        """计算指定持仓的市值"""
        pos = self._positions.get(code)
        if pos is None:
            return 0.0
        return pos["shares"] * price

    def get_total_value(self, price_func) -> float:
        """计算总资产 = 现金 + 所有持仓市值"""
        pos_value = 0.0
        for code, pos in self._positions.items():
            p = price_func(code)
            if p is not None:
                pos_value += pos["shares"] * p
        return round(self._cash + pos_value, 2)

    def execute_order(self, code: str, shares: int, price: float) -> bool:
        """
        执行下单。
        shares > 0 → 买入；shares < 0 → 卖出。
        返回 True 表示成功执行。
        """
        if shares == 0:
            return False

        trade_value = abs(shares) * price
        commission = trade_value * self.commission_rate
        tax = trade_value * self.tax_rate if shares < 0 else 0.0  # 仅卖出收印花税

        if shares > 0:  # 买入
            total_cost = trade_value + commission
            if self._cash < total_cost:
                return False
            self._cash -= total_cost
            if code in self._positions:
                avg = (self._positions[code]["shares"] * self._positions[code]["cost"]
                       + trade_value) / (self._positions[code]["shares"] + shares)
                self._positions[code]["shares"] += shares
                self._positions[code]["cost"] = avg
                # 补仓：保留原有的峰值记录
            else:
                self._positions[code] = {"shares": shares, "cost": price}
                self._peak_prices[code] = price  # 新建持仓，以买入价作为初始峰值
        else:  # 卖出
            shares_abs = -shares
            if code not in self._positions or self._positions[code]["shares"] < shares_abs:
                return False
            self._positions[code]["shares"] -= shares_abs
            self._cash += (trade_value - commission - tax)
            if self._positions[code]["shares"] == 0:
                del self._positions[code]
                self._peak_prices.pop(code, None)  # 清仓后移除峰值记录

        return True

    def update_peak_prices(self, price_func) -> None:
        """每日更新所有持仓的最高价记录（用于移动止损判断）。"""
        for code in list(self._positions.keys()):
            p = price_func(code)
            if p is not None and p > self._peak_prices.get(code, 0):
                self._peak_prices[code] = p

    def get_stop_loss_triggers(self, price_func, pct: float) -> List[str]:
        """
        检查哪些持仓触发了移动止损。
        pct: 止损百分比（0.12 = -12%）。
        返回应卖出的代码列表。
        """
        if pct <= 0:
            return []
        triggers = []
        for code in list(self._positions.keys()):
            p = price_func(code)
            if p is None:
                continue
            peak = self._peak_prices.get(code)
            if peak and peak > 0:
                drawdown = (peak - p) / peak
                if drawdown >= pct:
                    triggers.append(code)
        return triggers

    def reset(self):
        """重置组合状态（用于多次回测）"""
        self._cash = self._initial_cash
        self._positions.clear()
        self._peak_prices.clear()


# ====================================================================
# 核心轮动策略 — 回测引擎
# ====================================================================
class RotationEngine:
    """
    核心资产轮动策略回测引擎。

    时序（每日）:
      1. 动量计算   — 仅在当日无缓存时触发
      2. sell 阶段   — 放量卖出 + 清仓非目标 + 超标削减
      3. buy 阶段    — 放量排除 + 等权买入/补仓
      4. end-of-day  — 资产快照记录
    """

    def __init__(self, data_fetcher, strategy_params: dict = None,
                 backtest_params: dict = None):
        self.data = data_fetcher
        self.params = strategy_params or STRATEGY_PARAMS
        bt = backtest_params or BACKTEST_PARAMS

        self.portfolio = Portfolio(
            initial_cash=bt["initial_cash"],
            commission_rate=bt["commission_rate"],
            tax_rate=bt["tax_rate"],
            slippage=bt["slippage"],
        )

        # 缓存每日动量评分（避免 sell / buy 重复计算）
        self._score_cache: Dict[str, Dict[str, float]] = {}  # {date_str: {code: score}}

        # 交易日志
        self.trades: List[dict] = []

        # 净值记录
        self.daily_records: List[DailyRecord] = []

    # ================================================================
    # 运行入口
    # ================================================================
    def run(self, start_date: str, end_date: str) -> List[DailyRecord]:
        """执行回测，返回净值序列。"""
        trading_days = self.data.get_trading_days()
        # 截取回测区间
        days = [d for d in trading_days if start_date <= d <= end_date]

        if not days:
            logger.warning("回测区间内无交易日")
            return []

        logger.info(f"开始回测: {days[0]} → {days[-1]}, 共 {len(days)} 个交易日")

        for date in days:
            # 清缓存（每个交易日重新计算动量）
            self._score_cache.pop(date, None)

            # 更新所有持仓的最高价（用于移动止损判断）
            price_func = lambda c: self._get_price(c, date) or 0
            self.portfolio.update_peak_prices(price_func)

            # ---- sell 阶段 ----
            self._sell_phase(date)

            # ---- buy 阶段 ----
            self._buy_phase(date)

            # ---- 日终快照 ----
            self._snapshot(date)

        logger.info(f"回测完成，共 {len(self.daily_records)} 条净值记录，"
                    f"{len(self.trades)} 条交易记录")
        return self.daily_records

    # ================================================================
    # sell 阶段（10:30 卖出）
    # ================================================================
    def _sell_phase(self, date: str):
        """卖出逻辑：止损卖出 → 放量卖出 → 不在目标池的清仓 → 超标削减"""
        params = self.params

        # ── 0. 移动止损检查 ──
        stop_pct = params.get("stop_loss_pct", 0.0)
        if stop_pct > 0:
            price_func = lambda c: self._get_price(c, date) or 0
            triggers = self.portfolio.get_stop_loss_triggers(price_func, stop_pct)
            for code in triggers:
                shares = self.portfolio.positions[code]["shares"]
                price = self._get_price(code, date)
                peak = self.portfolio._peak_prices.get(code, 0)
                if price and self.portfolio.execute_order(code, -shares, price):
                    dd = (peak - price) / peak * 100 if peak > 0 else 0
                    logger.info(f"[{date}] ⛔ 止损卖出 {code}（从高点¥{peak:.2f}回调{dd:.1f}%）")
                    self._log_trade(date, code, "止损卖出", shares, price)

        # 计算目标列表
        ranked = self._get_ranked_etfs(date)
        targets = set(ranked[:params["stock_sum"]])

        hold_codes = list(self.portfolio.positions.keys())

        # ── 1. 放量持仓 → 强制卖出 ──
        if params["enable_volume_check"]:
            for code in hold_codes:
                ratio = self._calc_volume_ratio(code, date)
                if ratio is not None and ratio > params["volume_threshold"]:
                    shares = self.portfolio.positions[code]["shares"]
                    price = self._get_price(code, date)
                    if price and self.portfolio.execute_order(code, -shares, price):
                        logger.debug(f"[{date}] 放量卖出 {code} (量比 {ratio:.2f})")

        # ── 2. 不在目标池的 → 清仓 ──
        hold_codes = list(self.portfolio.positions.keys())
        for code in hold_codes:
            if code not in targets:
                shares = self.portfolio.positions[code]["shares"]
                price = self._get_price(code, date)
                if price and self.portfolio.execute_order(code, -shares, price):
                    logger.debug(f"[{date}] 清仓 {code}（不在目标池）")

        # ── 3. 持仓超标 → 卖出排名靠后的 ──
        hold_codes = list(self.portfolio.positions.keys())
        ranked_holdings = [c for c in ranked if c in hold_codes]
        if len(ranked_holdings) > params["stock_sum"]:
            for code in ranked_holdings[params["stock_sum"]:]:
                shares = self.portfolio.positions[code]["shares"]
                price = self._get_price(code, date)
                if price and self.portfolio.execute_order(code, -shares, price):
                    logger.debug(f"[{date}] 超标削减 {code}")

    # ================================================================
    # buy 阶段（10:30 买入）
    # ================================================================
    def _buy_phase(self, date: str):
        """买入逻辑：动量筛选 → 放量排除 → 等权买入/补仓"""
        params = self.params

        # 1. 获取候选
        raw_targets = self._get_ranked_etfs(date)[:params["stock_sum"]]
        if not raw_targets:
            return

        # 2. 过滤放量标的
        if params["enable_volume_check"]:
            targets = []
            for code in raw_targets:
                ratio = self._calc_volume_ratio(code, date)
                if ratio is None or ratio <= params["volume_threshold"]:
                    targets.append(code)
                else:
                    logger.debug(f"[{date}] 放量排除买入 {code} (量比 {ratio:.2f})")
        else:
            targets = raw_targets

        if not targets:
            logger.debug(f"[{date}] 无符合买入条件的标的")
            return

        # 3. 买入
        total_value = self.portfolio.get_total_value(
            lambda c: self._get_price(c, date) or 0
        )
        target_value = total_value  # 100% 仓位
        weight = 1.0 / len(targets)

        for code in targets:
            price = self._get_price(code, date)
            if price is None or price == 0:
                continue

            target = target_value * weight
            current_pos = self.portfolio.positions.get(code)
            current_shares = current_pos["shares"] if current_pos else 0
            current_value = current_shares * price

            if current_shares == 0:
                # 新建仓位
                buy_value = min(target, self.portfolio.cash)
                if buy_value > max(params["min_money"], price * 100):
                    shares = int(buy_value / price / 100) * 100
                    if shares > 0:
                        ok = self.portfolio.execute_order(code, shares, price)
                        if ok:
                            self._log_trade(date, code, "买入", shares, price)
            else:
                # 补仓（低于目标 90% 时补足）
                if current_value < target * 0.9:
                    add_value = min(target - current_value, self.portfolio.cash)
                    if add_value > max(params["min_money"], price * 100):
                        shares = int(add_value / price / 100) * 100
                        if shares > 0:
                            ok = self.portfolio.execute_order(code, shares, price)
                            if ok:
                                self._log_trade(date, code, "补仓", shares, price)

    # ================================================================
    # 动量评分核心逻辑
    # ================================================================
    def _get_ranked_etfs(self, date: str) -> List[str]:
        """
        返回按动量得分降序排列的 ETF 列表。
        当日缓存命中则直接返回。
        """
        if date in self._score_cache:
            return self._score_cache[date]

        params = self.params
        pool = ETF_CODES

        # ── 1. 均线过滤（可选） ──
        if params["enable_ma_filter"]:
            pool = self._ma_filter(pool, params["ma_filter_days"], date)

        if not pool:
            self._score_cache[date] = []
            return []

        # ── 2. 动量打分 ──
        scores: Dict[str, float] = {}
        for code in pool:
            prices = self._get_close_prices(code, params["m_days"] + 1, date)
            if len(prices) < 5:  # 最少需要 5 个数据点
                continue

            # 加权线性回归（对数价格）
            y = np.log(prices)
            x = np.arange(len(y))
            w = np.linspace(1, 2, len(y))  # 近期权重更大

            slope, intercept = np.polyfit(x, y, 1, w=w)
            annual_ret = math.exp(slope * 250) - 1

            ss_res = np.sum(w * (y - (slope * x + intercept)) ** 2)
            ss_tot = np.sum(w * (y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

            score = annual_ret * r2

            # ── 风控：近3日有任何一日跌超5% → 归零 ──
            if len(prices) >= 4:
                ratios = [prices[-1] / prices[-2],
                          prices[-2] / prices[-3],
                          prices[-3] / prices[-4]]
                if min(ratios) < 0.95:
                    score = 0

            # 得分范围过滤
            max_score = params.get("score_max", 5.0)
            if 0 < score < max_score:
                scores[code] = score

        # 降序排列
        ranked = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)

        # ── 3. 板块约束（可选） ──
        max_per_sector = params.get("max_per_sector")
        if max_per_sector is not None and max_per_sector > 0:
            sector_count: Dict[str, int] = {}
            filtered = []
            for code in ranked:
                sec = SECTOR_MAP.get(code, "其他")
                if sector_count.get(sec, 0) >= max_per_sector:
                    continue
                sector_count[sec] = sector_count.get(sec, 0) + 1
                filtered.append(code)
            ranked = filtered

        self._score_cache[date] = ranked
        return ranked

    # ================================================================
    # 工具函数
    # ================================================================

    def _ma_filter(self, codes: List[str], days: int, date: str) -> List[str]:
        """过滤：仅保留当前价 >= N 日均价的标的"""
        valid = []
        for code in codes:
            df = self.data.get_history(code, days, date)
            if df is None or len(df) < days:
                continue
            ma = df["close"].mean()
            cur = df["close"].iloc[-1]
            if cur >= ma:
                valid.append(code)
        return valid

    def _calc_volume_ratio(self, code: str, date: str) -> Optional[float]:
        """
        计算当日成交量 / 历史日均成交量。
        比值 > threshold 视为放量，否则返回 None。
        """
        params = self.params
        lookback = params["volume_lookback"]

        # 取 lookback+1 天（含当日）
        df = self.data.get_history(code, lookback + 1, date)
        if df is None or len(df) < lookback + 1:
            return None

        hist_vol = df["volume"].iloc[:-1].mean()  # 历史均值（不含当日）
        if hist_vol <= 0:
            return None

        today_vol = df["volume"].iloc[-1]
        ratio = today_vol / hist_vol
        return ratio if ratio > 0 else None

    def _get_price(self, code: str, date: str) -> Optional[float]:
        """获取收盘价（缓存层）"""
        return self.data.get_price(code, date)

    def _get_close_prices(self, code: str, count: int, end_date: str) -> np.ndarray:
        """获取最近 count 个收盘价，不足时返回空数组。"""
        df = self.data.get_history(code, count, end_date)
        if df is None or len(df) < 2:
            return np.array([])
        return df["close"].values.astype(float)

    def _log_trade(self, date: str, code: str, action: str, shares: int, price: float):
        """记录交易。"""
        self.trades.append({
            "date": date,
            "code": code,
            "action": action,
            "shares": shares,
            "price": round(price, 4),
            "value": round(shares * price, 2),
        })

    def _snapshot(self, date: str):
        """记录当日净值快照。"""
        total = self.portfolio.get_total_value(
            lambda c: self._get_price(c, date) or 0
        )
        holdings = []
        for code, pos in self.portfolio.positions.items():
            p = self._get_price(code, date)
            if p:
                holdings.append((code, pos["shares"], round(p, 4)))

        record = DailyRecord(
            date=date,
            total_value=round(total, 2),
            cash=round(self.portfolio.cash, 2),
            holdings=holdings,
        )
        self.daily_records.append(record)


# ====================================================================
# 绩效分析
# ====================================================================
def calc_performance(records: List[DailyRecord]) -> dict:
    """
    根据净值序列计算回测绩效指标。
    """
    if len(records) < 2:
        return {"error": "数据不足"}

    dates = [r.date for r in records]
    values = [r.total_value for r in records]

    init_val = values[0]
    final_val = values[-1]
    total_return = (final_val / init_val) - 1

    # 年化收益率（使用实际自然日计算）
    start_dt = datetime.strptime(dates[0], "%Y%m%d")
    end_dt = datetime.strptime(dates[-1], "%Y%m%d")
    years = (end_dt - start_dt).days / 365.25
    annual_return = (final_val / init_val) ** (1 / years) - 1 if years > 0 else 0

    # 最大回撤
    peak = values[0]
    max_dd = 0.0
    max_dd_start = dates[0]
    max_dd_end = dates[0]
    current_dd_start = dates[0]

    for i, v in enumerate(values):
        if v > peak:
            peak = v
            current_dd_start = dates[i]
        dd = (peak - v) / peak
        if dd > max_dd:
            max_dd = dd
            max_dd_start = current_dd_start
            max_dd_end = dates[i]

    # 日收益率序列 → 夏普比率
    daily_returns = [values[i] / values[i - 1] - 1 for i in range(1, len(values))]
    dr_series = np.array(daily_returns)
    sharpe = np.nan
    if len(dr_series) > 0 and np.std(dr_series) > 0:
        sharpe = np.mean(dr_series) / np.std(dr_series) * np.sqrt(242)

    # 胜率
    wins = sum(1 for r in daily_returns if r > 0)
    total = len(daily_returns)
    win_rate = wins / total if total > 0 else 0

    return {
        "start_date": dates[0],
        "end_date": dates[-1],
        "trading_days": len(records),
        "initial_value": init_val,
        "final_value": final_val,
        "total_return": total_return,
        "annual_return": annual_return,
        "max_drawdown": max_dd,
        "max_drawdown_period": f"{max_dd_start} ~ {max_dd_end}",
        "sharpe_ratio": round(sharpe, 3) if not np.isnan(sharpe) else "N/A",
        "win_rate": win_rate,
        "profit_factor": "N/A",  # 可扩展
    }


def print_performance(perf: dict):
    """格式化输出绩效。"""
    if "error" in perf:
        print(f"\n  ⚠ {perf['error']}")
        return

    print(f"\n{'=' * 50}")
    print(f"  回测绩效报告")
    print(f"{'=' * 50}")
    print(f"  回测区间:    {perf['start_date']} → {perf['end_date']}")
    print(f"  交易日数:    {perf['trading_days']}")
    print(f"  初始资金:    ¥{perf['initial_value']:>12,.2f}")
    print(f"  最终总值:    ¥{perf['final_value']:>12,.2f}")
    print(f"  ─────────────────────────────")
    print(f"  总收益率:    {perf['total_return']:>+11.2%}")
    print(f"  年化收益:    {perf['annual_return']:>+11.2%}")
    print(f"  最大回撤:    {perf['max_drawdown']:>11.2%}")
    print(f"  回撤区间:    {perf['max_drawdown_period']}")
    print(f"  夏普比率:    {perf.get('sharpe_ratio', 'N/A')}")
    print(f"  日胜率:      {perf['win_rate']:>11.2%}")
    print(f"{'=' * 50}")
