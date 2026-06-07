"""
七星高照 ETF 轮动策略 — 本地回测引擎
======================================
移植自聚宽原版七星高照 V1.6

与原版的关键差异：
 ① 溢价率过滤 → 本地暂无 IOPV 数据源，默认关闭
 ② 防御ETF（511880）→ 用真实价格数据模拟（不存在则视为现金）
 ③ 聚宽实时API（get_current_data / attribute_history）→ 本地DataFetcher
"""

import math
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import pandas as pd

from strategies.qi_xing_config import (
    QI_XING_PARAMS,
    QI_XING_BACKTEST,
    QI_XING_CODES,
    QI_XING_POOL,
    DEFENSIVE_ETF,
    DEFENSIVE_NAME,
)
from backtest.engine import Portfolio, DailyRecord, calc_performance, print_performance

logger = logging.getLogger("qi_xing")


# ====================================================================
# 七星高照策略引擎
# ====================================================================
class QiXingEngine:
    """
    七星高照 ETF 轮动策略回测引擎。

    策略逻辑（每日）:
      1. 动量评分 → 放量过滤 → 短期动量过滤 → 得分排序
      2. Sell 阶段: 止损卖出 → 非目标清仓
      3. Defense 判断: 无目标 → 转入货币基金（511880）
      4. Buy 阶段:  等权买入目标ETF
      5. 日终快照
    """

    def __init__(self, data_fetcher, params: dict = None,
                 backtest_params: dict = None):
        self.data = data_fetcher
        self.p = params or QI_XING_PARAMS
        bt = backtest_params or QI_XING_BACKTEST

        self.portfolio = Portfolio(
            initial_cash=bt["initial_cash"],
            commission_rate=bt["commission_rate"],
            tax_rate=bt["tax_rate"],
            slippage=bt["slippage"],
        )

        # 缓存
        self._score_cache: Dict[str, List[dict]] = {}  # {date: [metrics, ...]}
        self._defensive_price_cache: Dict[str, float] = {}  # 防御ETF价格缓存

        # 交易日志
        self.trades: List[dict] = []
        # 净值记录
        self.daily_records: List[DailyRecord] = []

    # ================================================================
    # 主入口
    # ================================================================
    def run(self, start_date: str, end_date: str) -> List[DailyRecord]:
        """执行回测，返回净值序列。"""
        trading_days = self.data.get_trading_days()
        days = [d for d in trading_days if start_date <= d <= end_date]

        if not days:
            logger.warning("回测区间内无交易日")
            return []

        logger.info(f"七星高照回测: {days[0]} → {days[-1]}, 共 {len(days)} 天")

        for date in days:
            self._score_cache.pop(date, None)
            self._defensive_price_cache.pop(date, None)

            # Sell 阶段
            self._sell_phase(date)

            # Buy 阶段
            self._buy_phase(date)

            # 日终快照
            self._snapshot(date)

        logger.info(f"回测完成: {len(self.daily_records)} 条净值, "
                    f"{len(self.trades)} 条交易")
        return self.daily_records

    # ================================================================
    # Sell 阶段
    # ================================================================
    def _sell_phase(self, date: str):
        """
        卖出流程：
          1. 固定止损：持仓成本回撤 -5% 触发
          2. 非目标清仓：不在当日 Top N 的持仓全卖
        """
        # 0. 计算目标列表
        ranked = self._get_ranked_etfs(date)
        targets = self._apply_premium_filter(ranked, date)
        target_set = set(t["etf"] for t in targets[:self.p["holdings_num"]])

        # 1. 固定止损检查（原版逻辑：现价 ≤ 成本 × 0.95）
        stop_pct = self.p["stop_loss"]
        for code in list(self.portfolio.positions.keys()):
            price = self._get_price(code, date)
            if price is None:
                continue
            pos = self.portfolio.positions.get(code)
            if pos is None:
                continue
            cost = pos["cost"]
            if cost > 0 and price <= cost * stop_pct:
                shares = pos["shares"]
                if self.portfolio.execute_order(code, -shares, price):
                    loss_pct = (price / cost - 1) * 100
                    logger.info(f"[{date}] 🚨 止损卖出 {code} "
                                f"(成本¥{cost:.3f}→现价¥{price:.3f}, {loss_pct:+.2f}%)")
                    self._log_trade(date, code, "止损卖出", shares, price)

        # 2. 不在目标池 → 清仓
        for code in list(self.portfolio.positions.keys()):
            if code not in target_set:
                pos = self.portfolio.positions.get(code)
                if pos and pos["shares"] > 0:
                    price = self._get_price(code, date)
                    if price and self.portfolio.execute_order(code, -pos["shares"], price):
                        logger.debug(f"[{date}] 清仓 {code}（不在目标池）")
                        self._log_trade(date, code, "卖出", pos["shares"], price)

    # ================================================================
    # Buy 阶段
    # ================================================================
    def _buy_phase(self, date: str):
        """
        买入流程：
          1. 动量评分排序 → 短期动量过滤 → 放量过滤
          2. 溢价率过滤（默认关闭）
          3. 确定目标ETF列表（最多 holdings_num 只）
          4. 无目标 → 防御模式（转入货币基金511880）
          5. 等权买入
        """
        ranked = self._get_ranked_etfs(date)
        targets = self._apply_premium_filter(ranked, date)

        # 筛选最终目标
        final_targets = []
        for m in targets:
            if len(final_targets) >= self.p["holdings_num"]:
                break
            if m["score"] >= self.p["min_score"]:
                final_targets.append(m["etf"])
                logger.debug(f"[{date}] 🎯 目标 {len(final_targets)}: "
                             f"{m['etf']} 得分{m['score']:.4f}")

        # 防御模式
        if not final_targets:
            if self._defensive_available(date):
                final_targets = [DEFENSIVE_ETF]
                logger.info(f"[{date}] 🛡️ 防御模式 → {DEFENSIVE_ETF} {DEFENSIVE_NAME}")
            else:
                logger.info(f"[{date}] 💤 无目标，保持空仓")
                return

        # 获取总资产
        price_func = lambda c: self._get_price(c, date) or 0
        total_value = self.portfolio.get_total_value(price_func)
        target_per_etf = total_value / len(final_targets)

        for code in final_targets:
            price = self._get_price_for_buy(code, date)
            if price is None or price == 0:
                continue

            current_shares = 0
            if code in self.portfolio.positions:
                current_shares = self.portfolio.positions[code]["shares"]
            current_value = current_shares * price

            # 5%容差调仓（与原版一致）
            if (abs(current_value - target_per_etf) > target_per_etf * 0.05) \
               or current_shares == 0:
                diff_value = target_per_etf - current_value
                shares_delta = int(diff_value / price / 100) * 100

                if shares_delta > 0:
                    if self.portfolio.execute_order(code, shares_delta, price):
                        self._log_trade(date, code, "买入", shares_delta, price)
                elif shares_delta < 0:
                    # 减持
                    if self.portfolio.execute_order(code, shares_delta, price):
                        self._log_trade(date, code, "减持", -shares_delta, price)

    # ================================================================
    # 动量评分核心逻辑
    # ================================================================
    def _get_ranked_etfs(self, date: str) -> List[dict]:
        """
        计算所有ETF动量得分，返回按得分降序排列的列表。
        每日缓存命中则直接返回。
        """
        if date in self._score_cache:
            return self._score_cache[date]

        results = []
        for code in QI_XING_CODES:
            m = self._calc_momentum(code, date)
            if m is not None and self.p["min_score"] < m["score"] < self.p["max_score"]:
                results.append(m)

        results.sort(key=lambda x: x["score"], reverse=True)
        self._score_cache[date] = results
        return results

    def _calc_momentum(self, code: str, date: str) -> Optional[dict]:
        """计算单只ETF的动量指标 + 应用所有过滤条件。"""
        # 获取价格序列
        lookback = self.p["lookback_days"] + 20
        df = self.data.get_history(code, lookback, date)
        if df is None or len(df) < self.p["lookback_days"]:
            return None

        prices = df["close"].values.astype(float)
        if len(prices) < 2:
            return None

        # 1. 短期动量过滤（原版：10日收益 < 0 → 过滤）
        short_lb = self.p["short_lookback"]
        if self.p["use_short_momentum"] and len(prices) >= short_lb + 1:
            short_ret = prices[-1] / prices[-(short_lb + 1)] - 1
            short_annualized = (1 + short_ret) ** (250 / short_lb) - 1
            if short_annualized < self.p["short_momentum_threshold"]:
                return None

        # 2. 取动量周期内的数据
        recent = prices[-(self.p["lookback_days"] + 1):]

        # 3. 加权线性回归（与原版一致）
        y = np.log(recent)
        x = np.arange(len(y))
        weights = np.linspace(1, 2, len(y))
        slope, intercept = np.polyfit(x, y, 1, w=weights)
        annualized_ret = math.exp(slope * 250) - 1

        ss_res = np.sum(weights * (y - (slope * x + intercept)) ** 2)
        ss_tot = np.sum(weights * (y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0
        score = annualized_ret * r2

        # 4. 成交量过滤（原版：年化>1%且放量 → 过滤）
        if self.p["enable_volume_check"] and annualized_ret > self.p["volume_return_limit"]:
            vol_ratio = self._calc_volume_ratio(code, date)
            if vol_ratio is not None and vol_ratio > self.p["volume_threshold"]:
                name = self._get_name(code)
                logger.info(f"[{date}] 📉 {code} {name} 放量{vol_ratio:.1f}倍，过滤")
                return None

        # 5. 近3日单日跌幅过滤（原版：任何一日跌超3% → 得分归零）
        if len(recent) >= 4:
            ratios = [
                recent[-1] / recent[-2],
                recent[-2] / recent[-3],
                recent[-3] / recent[-4],
            ]
            if min(ratios) < self.p["loss"]:
                score = 0

        return {
            "etf": code,
            "etf_name": self._get_name(code),
            "annualized_returns": annualized_ret,
            "r_squared": r2,
            "score": score,
            "current_price": prices[-1],
            "short_annualized": short_annualized if self.p["use_short_momentum"] else 0,
        }

    # ================================================================
    # 溢价率过滤（占位 — 本地暂无 IOPV 数据源）
    # ================================================================
    def _apply_premium_filter(self, ranked: List[dict], date: str) -> List[dict]:
        """
        溢价率过滤。
        本地无法获取IOPV，该功能默认关闭。
        保留接口以供后续接入数据源后启用。
        """
        if not self.p.get("enable_premium_filter", False):
            return ranked
        # TODO: 接入 IOPV 数据后实现
        # 逻辑: premium > threshold → 从列表中移除
        return ranked

    # ================================================================
    # 防御ETF
    # ================================================================
    def _defensive_available(self, date: str) -> bool:
        """检查防御ETF是否有价格数据。"""
        price = self._get_price(DEFENSIVE_ETF, date)
        return price is not None and price > 0

    # ================================================================
    # 工具函数
    # ================================================================
    def _get_price(self, code: str, date: str) -> Optional[float]:
        """
        获取收盘价。
        防御ETF特殊处理。
        若当天无数据（不同ETF交易日历不一致），向前追溯最近价格。
        """
        if code == DEFENSIVE_ETF:
            return self._get_defensive_price(date)
        price = self.data.get_price(code, date)
        if price is not None:
            return price
        # 当日无数据 → 取最近的有效价格（避免净值虚跌）
        return self._get_last_price(code, date, max_lookback=20)

    def _get_last_price(self, code: str, date: str, max_lookback: int = 20) -> Optional[float]:
        """向前追溯最近 max_lookback 个交易日的有效价格。"""
        trading_days = self.data.get_trading_days()
        if date not in trading_days:
            return None
        idx = trading_days.index(date)
        for i in range(1, min(max_lookback, idx) + 1):
            prev = trading_days[idx - i]
            p = self.data.get_price(code, prev)
            if p is not None:
                return p
        return None

    def _get_price_for_buy(self, code: str, date: str) -> Optional[float]:
        """获取买入价（与 _get_price 相同，用于扩展）。"""
        return self._get_price(code, date)

    def _get_defensive_price(self, date: str) -> Optional[float]:
        """
        获取防御ETF价格。
        优先从数据源获取实价；若无数据则模拟为100元（货币基金净值稳定）。
        """
        if date in self._defensive_price_cache:
            return self._defensive_price_cache[date]
        price = self.data.get_price(DEFENSIVE_ETF, date)
        if price is None or price <= 0:
            # 无数据：模拟为100元，日收益为 1.5%/365（货币基金收益）
            prev_dates = self.data.get_trading_days()
            if prev_dates and date in prev_dates:
                idx = prev_dates.index(date)
                if idx > 0:
                    prev_price = self._get_defensive_price(prev_dates[idx - 1])
                    price = prev_price * (1 + 0.015 / 365)
                else:
                    price = 100.0
            else:
                price = 100.0
        self._defensive_price_cache[date] = price
        return price

    def _calc_volume_ratio(self, code: str, date: str) -> Optional[float]:
        """计算当日成交量 / 历史日均成交量。"""
        lookback = self.p["volume_lookback"]
        df = self.data.get_history(code, lookback + 1, date)
        if df is None or len(df) < lookback + 1:
            return None
        hist_vol = df["volume"].iloc[:-1].mean()
        if hist_vol <= 0:
            return None
        ratio = df["volume"].iloc[-1] / hist_vol
        return ratio if ratio > 0 else None

    def _get_name(self, code: str) -> str:
        """获取ETF中文名。"""
        for c, name in QI_XING_POOL:
            if c == code:
                return name
        if code == DEFENSIVE_ETF:
            return DEFENSIVE_NAME
        return ""

    def _log_trade(self, date: str, code: str, action: str,
                   shares: int, price: float):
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
        price_func = lambda c: self._get_price(c, date) or 0
        total = self.portfolio.get_total_value(price_func)
        holdings = []
        for code, pos in self.portfolio.positions.items():
            p = self._get_price(code, date)
            if p:
                holdings.append((code, pos["shares"], round(p, 4)))

        self.daily_records.append(DailyRecord(
            date=date,
            total_value=round(total, 2),
            cash=round(self.portfolio.cash, 2),
            holdings=holdings,
        ))


# ====================================================================
# 便捷调用
# ====================================================================
def get_qi_xing_name_map() -> dict:
    """返回 {code: name} 映射字典。"""
    nm = {c: n for c, n in QI_XING_POOL}
    nm[DEFENSIVE_ETF] = DEFENSIVE_NAME
    return nm
