"""
Crisis-Proof Alpha — A股版回测引擎
====================================
核心逻辑：
  1. DTR = 0.50×ROC(8w) + 0.25×ROC(16w) + 0.25×ROC(32w)
  2. 绝对动量过滤：沪深300 > 200日均线
  3. 选DTR前3名，等权持有
  4. 自适应仓位（牛市满仓/熊市半仓）
  5. 5%跟踪止损 + 周频调仓
"""

import math
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

from data.fetchers import LocalCsvDataFetcher
from backtest.crisis_proof_config import (
    CRISIS_PROOF_CODES, CRISIS_PROOF_NAMES, ASSET_CATEGORIES,
    STRATEGY_PARAMS, BACKTEST_PARAMS, BENCHMARK_ETF,
    BENCHMARK_NAME, CASH_ETF, CASH_NAME,
)

logger = logging.getLogger("crisis_proof")


# ════════════════════════════════════════════════════════════════
# 净值记录
# ════════════════════════════════════════════════════════════════

class DailyRecord:
    def __init__(self, date: str, total_value: float, cash: float,
                 holdings: List[Tuple[str, int, float, float]] = None,
                 scores: Dict[str, float] = None,
                 regime: str = "",
                 leverage: float = 1.0):
        self.date = date
        self.total_value = total_value
        self.cash = cash
        self.holdings = holdings or []  # [(code, shares, price, score)]
        self.scores = scores or {}       # 当日各ETF的DTR得分
        self.regime = regime             # bull / bear
        self.leverage = leverage


# ════════════════════════════════════════════════════════════════
# 组合管理
# ════════════════════════════════════════════════════════════════

class CrisisPortfolio:
    def __init__(self, initial_cash: float, commission_rate: float,
                 tax_rate: float, slippage: float):
        self._cash = initial_cash
        self._initial = initial_cash
        self.commission_rate = commission_rate
        self.tax_rate = tax_rate
        self.slippage = slippage

        # {code: {"shares": int, "cost": float}}
        self._positions: Dict[str, Dict] = {}
        # 跟踪止损：记录每只持仓的最高价
        self._peak_prices: Dict[str, float] = {}

    @property
    def cash(self) -> float:
        return round(self._cash, 2)

    @property
    def positions(self) -> Dict[str, Dict]:
        return self._positions

    def get_total_value(self, price_func) -> float:
        val = sum(pos["shares"] * (price_func(c) or 0)
                  for c, pos in self._positions.items())
        return round(self._cash + val, 2)

    def execute_order(self, code: str, shares: int, price: float) -> bool:
        if shares == 0:
            return False
        trade_val = abs(shares) * price
        commission = trade_val * self.commission_rate
        tax = trade_val * self.tax_rate if shares < 0 else 0.0

        if shares > 0:  # 买入
            total_cost = trade_val + commission
            if self._cash < total_cost:
                return False
            self._cash -= total_cost
            if code in self._positions:
                old = self._positions[code]
                new_shares = old["shares"] + shares
                new_cost = (old["shares"] * old["cost"] + trade_val) / new_shares
                old["shares"] = new_shares
                old["cost"] = new_cost
            else:
                self._positions[code] = {"shares": shares, "cost": price}
                self._peak_prices[code] = price
        else:  # 卖出
            shares_abs = -shares
            if code not in self._positions:
                return False
            pos = self._positions[code]
            if pos["shares"] < shares_abs:
                return False
            pos["shares"] -= shares_abs
            self._cash += trade_val - commission - tax
            if pos["shares"] == 0:
                del self._positions[code]
                self._peak_prices.pop(code, None)
        return True

    def update_peak_prices(self, price_func) -> None:
        """每日更新持仓最高价（用于跟踪止损）。"""
        for code in list(self._positions.keys()):
            p = price_func(code)
            if p is not None and p > self._peak_prices.get(code, 0):
                self._peak_prices[code] = p

    def get_trailing_stop_triggers(self, price_func, pct: float) -> List[str]:
        """检查哪些持仓触发了跟踪止损。"""
        triggers = []
        for code in list(self._positions.keys()):
            p = price_func(code)
            if p is None:
                continue
            peak = self._peak_prices.get(code)
            if peak and peak > 0:
                dd = (peak - p) / peak
                if dd >= pct:
                    triggers.append(code)
        return triggers

    def reset(self):
        self._cash = self._initial
        self._positions.clear()
        self._peak_prices.clear()


# ════════════════════════════════════════════════════════════════
# Crisis-Proof Alpha 引擎
# ════════════════════════════════════════════════════════════════

class CrisisProofEngine:
    """
    Crisis-Proof Alpha 策略引擎（A股适配版）。

    时序（每日）:
      1. 更新持仓最高价（跟踪止损用）
      2. 检查跟踪止损
      3. 如果是周初 → DTR评分 → 选股 → 调仓
      4. 日终快照
    """

    def __init__(self, data_fetcher, strategy_params: dict = None,
                 backtest_params: dict = None):
        self.data = data_fetcher
        self.params = strategy_params or STRATEGY_PARAMS
        bt = backtest_params or BACKTEST_PARAMS

        self.portfolio = CrisisPortfolio(
            initial_cash=bt["initial_cash"],
            commission_rate=bt["commission_rate"],
            tax_rate=bt["tax_rate"],
            slippage=bt["slippage"],
        )

        # DTR 缓存（避免重复计算）
        self._dtr_cache: Dict[str, Dict[str, float]] = {}
        # 运行状态
        self._regime = "bull"
        self._target_positions: List[str] = []

        # 记录
        self.trades: List[dict] = []
        self.daily_records: List[DailyRecord] = []

    # ════════════════════════════════════════════════════════════
    # 运行入口
    # ════════════════════════════════════════════════════════════

    def run(self, start_date: str, end_date: str,
            etf_codes: List[str] = None) -> List[DailyRecord]:
        """执行回测。"""
        pool = etf_codes or CRISIS_PROOF_CODES
        trading_days = self.data.get_trading_days()
        days = [d for d in trading_days if start_date <= d <= end_date]
        if not days:
            logger.warning("回测区间无交易日")
            return []

        logger.info(f"Crisis-Proof 回测: {days[0]} → {days[-1]}, {len(days)}日")

        for idx, date in enumerate(days):
            price_func = lambda c: self._get_price(c, date) or 0

            # 1. 更新最高价
            self.portfolio.update_peak_prices(price_func)

            # 2. 跟踪止损检查
            self._check_trailing_stop(date)

            # 3. 周初调仓
            if self._is_week_start(idx, days):
                self._rebalance(date, pool)

            # 4. 日终快照
            self._snapshot(date, pool)

        logger.info(f"回测完成: {len(self.daily_records)} 条记录, "
                    f"{len(self.trades)} 笔交易")
        return self.daily_records

    # ════════════════════════════════════════════════════════════
    # 日期判断
    # ════════════════════════════════════════════════════════════

    @staticmethod
    def _is_week_start(idx: int, days: List[str]) -> bool:
        if idx == 0:
            return True
        cur = datetime.strptime(days[idx], "%Y%m%d")
        prev = datetime.strptime(days[idx - 1], "%Y%m%d")
        return cur.isoweekday() < prev.isoweekday()

    # ════════════════════════════════════════════════════════════
    # DTR 评分核心
    # ════════════════════════════════════════════════════════════

    def _calc_dtr_scores(self, date: str, etf_codes: List[str]) -> Dict[str, float]:
        """
        计算多时间维度加权动量得分。
        DTR = 0.50×ROC(8w) + 0.25×ROC(16w) + 0.25×ROC(32w)
        使用交易日换算（1周≈5天）。
        """
        if date in self._dtr_cache:
            return self._dtr_cache[date]

        weights = self.params["dtr_weights"]
        lookback_days = self.params["dtr_lookback_days"]
        scores = {}

        for code in etf_codes:
            df = self.data.get_history(code, max(lookback_days) + 1, date)
            if df is None or len(df) < max(lookback_days) + 1:
                continue

            closes = df["close"].values.astype(float)
            if len(closes) < max(lookback_days) + 1:
                continue

            current = closes[-1]

            # 计算三个时间维度的 ROC
            roc_values = []
            valid = True
            for days in lookback_days:
                if days >= len(closes):
                    valid = False
                    break
                ref = closes[-(days + 1)]
                if ref <= 0:
                    valid = False
                    break
                roc = current / ref - 1
                roc_values.append(roc)

            if not valid or len(roc_values) != 3:
                continue

            # DTR = 加权和
            dtr = sum(w * r for w, r in zip(weights, roc_values))
            scores[code] = round(dtr, 6)

        self._dtr_cache[date] = scores
        return scores

    # ════════════════════════════════════════════════════════════
    # 绝对动量过滤
    # ════════════════════════════════════════════════════════════

    def _check_absolute_momentum(self, date: str) -> bool:
        """沪深300ETF > 200日均线 → True 表示可以持仓。"""
        ma_days = self.params["abs_momentum_ma_days"]
        df = self.data.get_history(BENCHMARK_ETF, ma_days + 10, date)
        if df is None or len(df) < ma_days:
            return True

        closes = df["close"].values.astype(float)
        ma200 = np.mean(closes[-ma_days:])
        current = closes[-1]
        above = current > ma200
        logger.debug(f"[{date}] 绝对动量: {BENCHMARK_NAME} "
                     f"{'✅ 牛市' if above else '❌ 熊市'}")
        return above

    def _passes_per_etf_momentum(self, code: str, date: str) -> bool:
        """
        个股绝对动量：ETF价格 > 自身200日均线。
        替代全局HS300过滤，让每个ETF独立判断。
        """
        ma_days = self.params["abs_momentum_ma_days"]
        df = self.data.get_history(code, ma_days + 10, date)
        if df is None or len(df) < ma_days:
            return True  # 数据不足默认允许
        closes = df["close"].values.astype(float)
        ma200 = np.mean(closes[-ma_days:])
        current = closes[-1]
        return current > ma200

    # ════════════════════════════════════════════════════════════
    # 仓位管理（自适应杠杆 → 仓位比例）
    # ════════════════════════════════════════════════════════════

    def _get_position_ratio(self, date: str) -> float:
        """根据市场状态返回仓位比例。"""
        if self._check_absolute_momentum(date):
            self._regime = "bull"
            return self.params["bull_position"]
        else:
            self._regime = "bear"
            return self.params["bear_position"]

    # ════════════════════════════════════════════════════════════
    # 调仓
    # ════════════════════════════════════════════════════════════

    def _rebalance(self, date: str, etf_codes: List[str]):
        """
        周频调仓：
        1. 计算所有 ETF 的 DTR 得分
        2. 绝对动量过滤
        3. 选前 3 名
        4. 等权买入
        """
        scores = self._calc_dtr_scores(date, etf_codes)
        if not scores:
            return

        # 按 DTR 降序排列
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # 过滤：DTR > 0
        candidates = [(c, s) for c, s in ranked
                      if not self.params["min_positive_score"] or s > 0]

        # 取前 N 名
        top_n = self.params["top_n"]
        targets = [c for c, _ in candidates[:top_n]]

        self._target_positions = targets
        position_ratio = 1.0  # 始终满仓，验证DTR选股本身的效果

        # ── Debug 输出 ──
        top5_str = "; ".join(
            f"{CRISIS_PROOF_NAMES.get(c, c)}: {s:.4f}"
            for c, s in ranked[:5]
        ) if ranked else "无"
        logger.info(f"[{date}] 市态={self._regime.upper()} "
                    f"仓位={position_ratio:.0%} "
                    f"DTR前3: {top5_str}")

        total_value = self.portfolio.get_total_value(
            lambda c: self._get_price(c, date) or 0)

        # ── 卖出不在目标列表 + 止损触发的 ──
        for code in list(self.portfolio._positions.keys()):
            if code not in targets:
                price = self._get_price(code, date)
                if price:
                    shares = self.portfolio._positions[code]["shares"]
                    if self.portfolio.execute_order(code, -shares, price):
                        self._log_trade(date, code, "调出", shares, price)
                        logger.debug(f"  调出 {code}（不在目标）")

        # ── 绝对动量过滤 → 熊市半仓 ──
        available_capital = total_value * position_ratio
        cash_for_buy = max(0, available_capital - (
            total_value - self.portfolio.cash
        ))

        # ── 买入目标 ──
        if targets and cash_for_buy > 0:
            per_target = cash_for_buy / len(targets)
            for code in targets:
                price = self._get_price(code, date)
                if price is None or price <= 0:
                    continue
                # 如果已持有，跳过（先卖后买策略里已经在上面卖出了）
                if code in self.portfolio._positions:
                    continue
                shares = int(per_target / price / 100) * 100
                if shares > 0 and self.portfolio.execute_order(
                        code, shares, price):
                    self._log_trade(date, code, "买入", shares, price)
                    logger.debug(f"  买入 {code} {shares}股@{price}")
        elif cash_for_buy > 0 and self._regime == "bear":
            # 熊市：多余现金买入国债ETF
            price = self._get_price(CASH_ETF, date)
            if price and price > 0:
                shares = int(cash_for_buy / price / 100) * 100
                if shares > 0 and self.portfolio.execute_order(
                        CASH_ETF, shares, price):
                    self._log_trade(date, CASH_ETF, "防御买入", shares, price)
                    logger.info(f"  防御建仓 {CASH_NAME}")

    def _check_trailing_stop(self, date: str):
        """5%跟踪止损检查（每日）。"""
        pct = self.params["trailing_stop_pct"]
        if pct <= 0:
            return
        price_func = lambda c: self._get_price(c, date) or 0
        triggers = self.portfolio.get_trailing_stop_triggers(price_func, pct)
        for code in triggers:
            shares = self.portfolio._positions[code]["shares"]
            price = self._get_price(code, date)
            peak = self.portfolio._peak_prices.get(code, 0)
            if price and self.portfolio.execute_order(code, -shares, price):
                dd = (peak - price) / peak * 100 if peak > 0 else 0
                logger.info(f"[{date}] ⛔ 跟踪止损 {code} "
                            f"从高点¥{peak:.2f}回调{dd:.1f}%")
                self._log_trade(date, code, "止损", shares, price)

    # ════════════════════════════════════════════════════════════
    # 工具函数
    # ════════════════════════════════════════════════════════════

    def _get_price(self, code: str, date: str) -> Optional[float]:
        return self.data.get_price(code, date)

    def _log_trade(self, date: str, code: str, action: str,
                   shares: int, price: float):
        self.trades.append({
            "date": date, "code": code, "action": action,
            "shares": shares,
            "price": round(price, 4),
            "value": round(shares * price, 2),
        })

    def _snapshot(self, date: str, etf_codes: List[str] = None):
        """记录当日快照。"""
        price_func = lambda c: self._get_price(c, date) or 0
        total = self.portfolio.get_total_value(price_func)

        holdings = []
        for code, pos in self.portfolio._positions.items():
            p = price_func(code)
            if p:
                score = self._dtr_cache.get(date, {}).get(code, 0)
                holdings.append((code, pos["shares"], round(p, 4), score))

        # 获取当日DTR得分
        scores = self._dtr_cache.get(date, {})

        record = DailyRecord(
            date=date,
            total_value=round(total, 2),
            cash=round(self.portfolio.cash, 2),
            holdings=holdings,
            scores=scores,
            regime=self._regime,
            leverage=self._get_position_ratio(date),
        )
        self.daily_records.append(record)


# ════════════════════════════════════════════════════════════════
# 绩效计算
# ════════════════════════════════════════════════════════════════

def calc_performance(records: List[DailyRecord]) -> dict:
    if len(records) < 2:
        return {"error": "数据不足"}
    values = [r.total_value for r in records]
    init_v = values[0]
    final_v = values[-1]
    total_ret = (final_v / init_v) - 1

    start_dt = datetime.strptime(records[0].date, "%Y%m%d")
    end_dt = datetime.strptime(records[-1].date, "%Y%m%d")
    years = (end_dt - start_dt).days / 365.25
    annual_ret = (final_v / init_v) ** (1 / years) - 1 if years > 0 else 0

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

    daily_ret = [values[i] / values[i - 1] - 1 for i in range(1, len(values))]
    dr = np.array(daily_ret)
    sharpe = np.nan
    if len(dr) > 0 and np.std(dr) > 0:
        sharpe = np.mean(dr) / np.std(dr) * np.sqrt(242)

    wins = sum(1 for r in daily_ret if r > 0)
    win_rate = wins / len(daily_ret) if daily_ret else 0

    # 计算盈亏比（平均盈利/平均亏损）
    gains = [r for r in daily_ret if r > 0]
    losses = [r for r in daily_ret if r < 0]
    avg_gain = np.mean(gains) * 100 if gains else 0
    avg_loss = abs(np.mean(losses)) * 100 if losses else 0
    profit_loss_ratio = round(avg_gain / avg_loss, 2) if avg_loss > 0 else "N/A"

    # 年化波动率
    annual_vol = np.std(dr) * np.sqrt(242) if len(dr) > 0 else 0

    # Calmar 比率
    calmar = annual_ret / max_dd if max_dd > 0 else "N/A"

    return {
        "start_date": records[0].date,
        "end_date": records[-1].date,
        "trading_days": len(records),
        "initial_value": init_v,
        "final_value": final_v,
        "total_return": total_ret,
        "annual_return": annual_ret,
        "max_drawdown": max_dd,
        "max_drawdown_period": f"{max_dd_start} ~ {max_dd_end}",
        "sharpe_ratio": round(sharpe, 3) if not np.isnan(sharpe) else "N/A",
        "calmar_ratio": round(calmar, 3) if isinstance(calmar, float) else calmar,
        "annual_volatility": round(annual_vol, 4),
        "win_rate": win_rate,
        "profit_loss_ratio": profit_loss_ratio,
        "avg_gain_pct": round(avg_gain, 3),
        "avg_loss_pct": round(avg_loss, 3),
    }


def print_performance(perf: dict):
    if "error" in perf:
        print(f"\n  ⚠ {perf['error']}")
        return

    print(f"\n{'=' * 55}")
    print(f"  Crisis-Proof Alpha（A股适配版）")
    print(f"  回测绩效报告")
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
    print(f"  Calmar比率:  {perf.get('calmar_ratio', 'N/A')}")
    print(f"  年化波动:    {perf.get('annual_volatility', 'N/A')}")
    print(f"  日胜率:      {perf['win_rate']:>11.2%}")
    print(f"  盈亏比:      {perf.get('profit_loss_ratio', 'N/A')}")
    print(f"  平均盈利:    {perf.get('avg_gain_pct', 'N/A')}%")
    print(f"  平均亏损:    {perf.get('avg_loss_pct', 'N/A')}%")
    print(f"{'=' * 55}")
