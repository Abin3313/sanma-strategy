"""
三马策略 — 个股数据获取模块
===========================
为三马策略提供个股日线价格、财务指标、指数成分股、行业分类等数据。
数据来源优先级：本地CSV > Tushare Pro > akshare

需缓存到 .cache/ 目录避免重复 API 调用。
"""

import os
import sys
import pickle
import hashlib
import time
import math
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import numpy as np
import pandas as pd
import tushare as ts
import akshare as ak

logger = logging.getLogger("stock_fetcher")

# ── 路径 ──
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
DATA_STORAGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_storage"
)

# Tushare Token
TUSHARE_TOKEN = "2876ea85cb005fb5fa17c809a98174f2d5aae8b1f830110a5ead6211"


# ════════════════════════════════════════════════════════════════
# 代码格式转换工具
# ════════════════════════════════════════════════════════════════

def convert_to_tushare_code(code: str) -> str:
    """
    将聚宽代码格式转换为 Tushare 格式。
    聚宽: 000001.XSHE / 600000.XSHG / 399101.XSHE
    Tushare: 000001.SZ / 600000.SH / 399101.SZ
    """
    code = code.strip()
    if "." not in code:
        return code
    symbol, exchange = code.split(".")
    if exchange == "XSHE":
        return f"{symbol}.SZ"
    elif exchange == "XSHG":
        return f"{symbol}.SH"
    return code


def convert_from_tushare_code(code: str) -> str:
    """Tushare 代码转聚宽格式。"""
    if "." not in code:
        return code
    symbol, exchange = code.split(".")
    if exchange == "SZ":
        return f"{symbol}.XSHE"
    elif exchange == "SH":
        return f"{symbol}.XSHG"
    return code


def code_to_akshare(code: str) -> str:
    """Tushare/聚宽代码转 akshare 纯数字格式 (如 000001.SZ -> 000001)。"""
    return code.split(".")[0]


# ════════════════════════════════════════════════════════════════
# 个股日线数据获取器
# ════════════════════════════════════════════════════════════════

class StockDataFetcher:
    """
    个股日线数据 + 财务指标 + 指数成分股 + 行业分类 的统一获取层。
    使用前复权价格（qfq），与聚宽 use_real_price=True 对齐。
    """

    def __init__(self, tushare_token: str = TUSHARE_TOKEN,
                 data_storage_dir: str = DATA_STORAGE_DIR,
                 adjust: str = "qfq"):
        self._tushare_token = tushare_token
        self._data_dir = data_storage_dir
        self._adj = adjust  # ""=不复权, "qfq"=前复权, "hfq"=后复权
        self._pro: Optional[ts.pro_api] = None

        # 缓存
        self._daily_cache: Dict[str, pd.DataFrame] = {}       # {ts_code: DataFrame(index=trade_date)}
        self._financial_cache: Dict[str, pd.DataFrame] = {}   # {quarter_str: DataFrame}  stock_yjbb_em
        self._pb_mv_cache: Dict[str, pd.DataFrame] = {}       # {date_str: DataFrame}  daily_basic
        self._index_constituents: Dict[str, List[str]] = {}   # {index_code: [ts_codes]}
        self._industry_cache: Dict[str, str] = {}             # {ts_code: industry_name}
        self._trading_days: List[str] = []
        self._stock_basic_cache: Optional[pd.DataFrame] = None

    # ── Tushare 懒加载 ──
    @property
    def pro(self):
        if self._pro is None:
            self._pro = ts.pro_api(self._tushare_token)
        return self._pro

    # ═══════════════════════════════════════════════════
    # 1. 个股价格数据 (从本地CSV + Tushare补齐)
    # ═══════════════════════════════════════════════════

    def fetch_stock_prices(self, codes: List[str],
                           start_date: str, end_date: str) -> None:
        """
        批量获取个股日线价格数据。
        使用 Tushare Pro + 磁盘缓存（系统代理不影响 Tushare）。
        codes: Tushare格式代码列表，如 ["000001.SZ", "600000.SH"]
        """
        # ── 尝试从磁盘缓存加载 ──
        cache_key = self._price_cache_key(codes, start_date, end_date)
        if self._try_load_price_cache(cache_key):
            print(f"[StockData] 个股价格缓存命中: {len(self._daily_cache)} 只, "
                  f"{len(self._trading_days)} 个交易日")
            return

        # ── Tushare 批量获取 ──
        self._fill_from_tushare(codes, start_date, end_date)

        # 更新交易日历
        all_dates = set()
        for df in self._daily_cache.values():
            all_dates.update(df.index.tolist())
        self._trading_days = sorted(all_dates)

        # ── 写入磁盘缓存 ──
        self._save_price_cache(cache_key)
        print(f"[StockData] 个股价格: {len(self._daily_cache)}/{len(codes)} 只, "
              f"{len(self._trading_days)} 个交易日")

    def _price_cache_key(self, codes: List[str],
                         start_date: str, end_date: str) -> str:
        """生成价格缓存键（含复权类型）。"""
        code_hash = hashlib.md5("".join(sorted(codes)).encode()).hexdigest()[:8]
        adj_tag = self._adj if self._adj else "raw"
        return f"stock_prices_{adj_tag}_{start_date}_{end_date}_{code_hash}"

    def _try_load_price_cache(self, cache_key: str) -> bool:
        """尝试从磁盘加载价格缓存。"""
        path = os.path.join(CACHE_DIR, f"{cache_key}.pkl")
        if not os.path.exists(path):
            return False
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self._daily_cache = data["daily_cache"]
            self._trading_days = data["trading_days"]
            return True
        except Exception:
            return False

    def _save_price_cache(self, cache_key: str) -> None:
        """保存价格缓存到磁盘。"""
        if not self._daily_cache:
            return
        os.makedirs(CACHE_DIR, exist_ok=True)
        path = os.path.join(CACHE_DIR, f"{cache_key}.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "daily_cache": self._daily_cache,
                "trading_days": self._trading_days,
            }, f)
        print(f"  💾 价格缓存 → {path}")

    def _load_from_local_csv(self, codes: List[str],
                             start_date: str, end_date: str) -> List[str]:
        """从本地 CSV 加载个股价格数据（仅限ETF，个股大概率找不到）。"""
        csv_files = ["深圳1.CSV", "上证1.CSV"]
        all_parts = []
        for fname in csv_files:
            fpath = os.path.join(self._data_dir, fname)
            if not os.path.exists(fpath):
                continue
            df = pd.read_csv(fpath, encoding="gbk", low_memory=False,
                             dtype={"代码": str, "日期": str})
            df = df[df["代码"].isin(codes)]
            all_parts.append(df)

        if not all_parts:
            return codes[:]

        raw = pd.concat(all_parts, ignore_index=True)
        raw.replace("--", np.nan, inplace=True)
        raw = raw[(raw["日期"] >= start_date) & (raw["日期"] <= end_date)]
        raw.drop_duplicates(subset=["代码", "日期"], keep="last", inplace=True)

        found = set()
        for code in codes:
            sub = raw[raw["代码"] == code].copy()
            if sub.empty:
                continue
            sub.sort_values("日期", inplace=True)
            for col in ["开盘价(元)", "收盘价(元)", "最高价(元)", "最低价(元)", "成交量(股)"]:
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub.dropna(subset=["收盘价(元)"])
            if sub.empty:
                continue
            idx = pd.Index(sub["日期"].values, name="trade_date")
            clean = pd.DataFrame({
                "open": sub["开盘价(元)"].values.astype(float),
                "high": sub["最高价(元)"].values.astype(float),
                "low": sub["最低价(元)"].values.astype(float),
                "close": sub["收盘价(元)"].values.astype(float),
                "volume": sub["成交量(股)"].values.astype(float),
            }, index=idx)
            self._daily_cache[code] = clean
            found.add(code)

        return [c for c in codes if c not in found]

    def _fill_from_akshare(self, codes: List[str],
                            start_date: str, end_date: str) -> None:
        """
        用 akshare stock_zh_a_hist 批量获取个股价格。
        注意：系统代理可能影响 akshare，见 _fill_from_tushare。
        """
        # 系统代理 (127.0.0.1:7890) 会阻塞 akshare 东部货币网请求
        # 已退化到 Tushare，此处保留占位
        pass

    def _fill_from_tushare(self, codes: List[str],
                           start_date: str, end_date: str) -> None:
        """
        用 Tushare Pro 多线程批量获取个股价格数据。
        系统代理不影响 Tushare API，可正常使用。
        """
        if not codes:
            return

        # 预先过滤：跳过已缓存
        todo = [c for c in codes if c not in self._daily_cache]
        if not todo:
            return

        batch_size = len(todo)
        print(f"  Tushare获取 {batch_size} 只个股价格 ({start_date}~{end_date})...")
        print(f"  (首次将较慢，后续从缓存加载)")

        # 限速器：Tushare 免费版 200 次/分钟
        rate_lock = threading.Lock()
        last_call_time = [0.0]

        def rate_limited_request():
            with rate_lock:
                elapsed = time.time() - last_call_time[0]
                if elapsed < 0.35:
                    time.sleep(0.35 - elapsed)
                last_call_time[0] = time.time()

        completed = [0]
        error_lock = threading.Lock()

        def fetch_single(code):
            rate_limited_request()
            for attempt in range(3):
                try:
                    df = self.pro.daily(ts_code=code,
                                        start_date=start_date,
                                        end_date=end_date,
                                        adj=self._adj)
                    if df is not None and not df.empty:
                        df["trade_date"] = df["trade_date"].astype(str)
                        df.set_index("trade_date", inplace=True)
                        df.sort_index(inplace=True)
                        result = df[["open", "high", "low", "close", "vol"]].rename(columns={"vol": "volume"})
                        return code, result
                    return code, None
                except Exception as e:
                    if attempt < 2:
                        time.sleep(2.0)
                    else:
                        if batch_size < 100 or completed[0] < 5:
                            logger.debug(f"    ! {code}: {type(e).__name__}")
                        return code, None
            return code, None

        # 多线程执行（最多5个线程）
        fetched = 0
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {executor.submit(fetch_single, c): c for c in todo}
            for future in as_completed(futures):
                code, df = future.result()
                completed[0] += 1
                if df is not None and not df.empty:
                    self._daily_cache[code] = df
                    fetched += 1

                # 进度
                if batch_size >= 30:
                    if completed[0] % 20 == 0 or completed[0] == batch_size:
                        pct = completed[0] / batch_size * 100
                        print(f"    进度: {completed[0]}/{batch_size} ({pct:.0f}%) 成功{fetched}只", end="\r")

        if batch_size >= 30:
            print()
        print(f"  Tushare完成: {fetched}/{batch_size} 只")

    # ═══════════════════════════════════════════════════
    # 2. 财务指标数据 (akshare stock_yjbb_em)
    # ═══════════════════════════════════════════════════

    def fetch_all_financials(self, quarter_dates: List[str]) -> None:
        """
        批量拉取指定季度末的财务数据。
        quarter_dates: 季度末日期列表，如 ["20210331","20210630",...]
        使用 akshare stock_yjbb_em，每季度一个批次。
        """
        for qdate in quarter_dates:
            if qdate in self._financial_cache:
                continue
            try:
                df = ak.stock_yjbb_em(date=qdate)
                if df is not None and not df.empty:
                    # 标准化列名
                    df = df.rename(columns={
                        "股票代码": "code_aks",
                        "股票简称": "name",
                        "每股收益": "eps",
                        "净利润-净利润": "net_profit",
                        "净利润-同比增长": "netprofit_yoy",
                        "每股净资产": "bps",
                        "净资产收益率": "roe",
                        "每股经营现金流量": "ocfps",
                        "所处行业": "industry",
                        "最新公告日期": "ann_date",
                    })
                    # 归一化 ROE (stock_yjbb_em 中是百分比值如 2.83=2.83%)
                    # 转成小数 (0.0283)
                    if "roe" in df.columns:
                        df["roe"] = pd.to_numeric(df["roe"], errors="coerce") / 100.0
                    if "netprofit_yoy" in df.columns:
                        df["netprofit_yoy"] = pd.to_numeric(df["netprofit_yoy"], errors="coerce") / 100.0
                    if "eps" in df.columns:
                        df["eps"] = pd.to_numeric(df["eps"], errors="coerce")
                    if "bps" in df.columns:
                        df["bps"] = pd.to_numeric(df["bps"], errors="coerce")
                    if "ocfps" in df.columns:
                        df["ocfps"] = pd.to_numeric(df["ocfps"], errors="coerce")

                    # 代码标准化: akshare 纯数字 → Tushare 格式
                    df["ts_code"] = df["code_aks"].apply(
                        lambda x: self._aks_to_tushare_code(str(x)))

                    self._financial_cache[qdate] = df
                    print(f"  财务数据: {qdate} ({len(df)} 只股票)")
            except Exception as e:
                print(f"  ! stock_yjbb_em({qdate}) 失败: {e}")
            time.sleep(0.5)

    @staticmethod
    def _aks_to_tushare_code(code: str) -> str:
        """akshare 纯数字代码转 Tushare 格式。"""
        code = code.strip().zfill(6)
        if code.startswith("6") or code.startswith("9"):
            return f"{code}.SH"
        elif code.startswith("0") or code.startswith("3") or code.startswith("2"):
            return f"{code}.SZ"
        elif code.startswith("4") or code.startswith("8"):
            return f"{code}.BJ"
        return code

    def get_financial_at(self, ts_code: str, date: str) -> Optional[dict]:
        """
        获取指定股票在 date 之前最新的财务指标。
        返回 dict 包含 eps, bps, roe, ocfps, netprofit_yoy, industry, net_profit 等。
        """
        # 找到 date 之前最近的一个季度末
        q_dates = sorted([k for k in self._financial_cache.keys() if k <= date])
        if not q_dates:
            return None
        latest_q = q_dates[-1]
        df = self._financial_cache.get(latest_q)
        if df is None:
            return None
        row = df[df["ts_code"] == ts_code]
        if row.empty:
            return None
        row = row.iloc[0]
        result = {
            "quarter": latest_q,
            "eps": row.get("eps"),
            "bps": row.get("bps"),
            "roe": row.get("roe"),
            "ocfps": row.get("ocfps"),
            "netprofit_yoy": row.get("netprofit_yoy"),
            "net_profit": row.get("net_profit"),
            "industry": row.get("industry"),
        }
        # 去除 NaN
        return {k: v for k, v in result.items() if v is not None and not (isinstance(v, float) and math.isnan(v))}

    def get_industry(self, ts_code: str, date: str = "") -> Optional[str]:
        """获取个股行业分类（从财务缓存中提取）。"""
        # 尝试从所有财务缓存中找
        for qdate, df in sorted(self._financial_cache.items(), reverse=True):
            row = df[df["ts_code"] == ts_code]
            if not row.empty:
                industry = row.iloc[0].get("industry")
                if industry and str(industry) != "nan":
                    return str(industry)
        return None

    # ═══════════════════════════════════════════════════
    # 3. PB / 市值数据 (Tushare daily_basic)
    # ═══════════════════════════════════════════════════

    def fetch_pb_mv(self, trade_date: str, max_retries: int = 3) -> Optional[pd.DataFrame]:
        """
        获取指定交易日的 PB / 市值数据（全部股票）。
        缓存结果避免重复拉取。
        """
        if trade_date in self._pb_mv_cache:
            return self._pb_mv_cache[trade_date]

        for attempt in range(max_retries):
            try:
                df = self.pro.daily_basic(
                    trade_date=trade_date,
                    fields="ts_code,trade_date,pb,pe,total_mv,circ_mv"
                )
                if df is not None and len(df) > 0:
                    df["pb"] = pd.to_numeric(df["pb"], errors="coerce")
                    df["total_mv"] = pd.to_numeric(df["total_mv"], errors="coerce")
                    df["circ_mv"] = pd.to_numeric(df["circ_mv"], errors="coerce")
                    self._pb_mv_cache[trade_date] = df
                    return df
                return None
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep(1.5)
                else:
                    return None

    def get_pb(self, ts_code: str, date: str) -> Optional[float]:
        """获取个股在 date 的 PB 值（自动按需拉取）。"""
        if date not in self._pb_mv_cache:
            self.fetch_pb_mv(date)
        df = self._pb_mv_cache.get(date)
        if df is None or df.empty:
            return None
        row = df[df["ts_code"] == ts_code]
        if row.empty:
            return None
        return float(row.iloc[0]["pb"]) if pd.notna(row.iloc[0]["pb"]) else None

    def get_market_cap(self, ts_code: str, date: str) -> Tuple[Optional[float], Optional[float]]:
        """获取个股在 date 的总市值(亿)和流通市值(亿)（自动按需拉取）。"""
        if date not in self._pb_mv_cache:
            self.fetch_pb_mv(date)
        df = self._pb_mv_cache.get(date)
        if df is None or df.empty:
            return None, None
        row = df[df["ts_code"] == ts_code]
        if row.empty:
            return None, None
        total = float(row.iloc[0]["total_mv"]) if pd.notna(row.iloc[0]["total_mv"]) else None
        circ = float(row.iloc[0]["circ_mv"]) if pd.notna(row.iloc[0]["circ_mv"]) else None
        # Tushare total_mv 单位是万元，转为亿
        if total is not None:
            total = total / 10000.0
        if circ is not None:
            circ = circ / 10000.0
        return total, circ

    # ═══════════════════════════════════════════════════
    # 4. 指数成分股 (akshare index_stock_cons)
    # ═══════════════════════════════════════════════════

    def fetch_index_constituents(self, index_code: str) -> List[str]:
        """
        获取指数成分股（当前成分股）。
        index_code: 聚宽格式，如 '000300.XSHG', '399101.XSHE'
        返回 Tushare 格式代码列表。
        """
        # 转 akshare 格式（纯数字）
        ak_code = code_to_akshare(index_code)
        cache_key = f"index_{ak_code}"

        if cache_key in self._index_constituents:
            return self._index_constituents[cache_key]

        try:
            df = ak.index_stock_cons(symbol=ak_code)
            if df is not None and not df.empty:
                # akshare 返回的列: 品种代码 (纯数字)
                codes = []
                for _, row in df.iterrows():
                    raw = str(row.iloc[0]).strip().zfill(6)
                    codes.append(self._aks_to_tushare_code(raw))
                self._index_constituents[cache_key] = codes
                print(f"  指数 {index_code}: {len(codes)} 只成分股")
                return codes
        except Exception as e:
            print(f"  ! 获取 {index_code} 成分股失败: {e}")

        # 备用：使用 Tushare 获取（如果可用）
        return []

    # ═══════════════════════════════════════════════════
    # 5. 股票基本信息 (行业、上市日期等)
    # ═══════════════════════════════════════════════════

    def _ensure_stock_basic(self):
        """确保股票基础信息已加载。"""
        if self._stock_basic_cache is not None:
            return
        try:
            df = self.pro.stock_basic(
                exchange="", list_status="L",
                fields="ts_code,symbol,name,area,industry,list_date"
            )
            self._stock_basic_cache = df
        except Exception:
            self._stock_basic_cache = pd.DataFrame()

    def get_list_date(self, ts_code: str) -> Optional[str]:
        """获取上市日期。"""
        self._ensure_stock_basic()
        row = self._stock_basic_cache[self._stock_basic_cache["ts_code"] == ts_code]
        if row.empty:
            return None
        return str(row.iloc[0]["list_date"])

    # ═══════════════════════════════════════════════════
    # 6. 统一查询接口（兼容聚宽风格）
    # ═══════════════════════════════════════════════════

    def get_history(self, code: str, count: int,
                    end_date: Union[str, int]) -> Optional[pd.DataFrame]:
        """
        获取某只股票截至 end_date 的最多 count 条日线记录。
        code: Tushare 格式代码
        """
        df = self._daily_cache.get(code)
        if df is None or df.empty:
            return None
        end_date = str(end_date)
        mask = df.index <= end_date
        subset = df.loc[mask]
        if subset.empty:
            return None
        return subset.iloc[-count:]

    def get_price(self, code: str, date: Union[str, int]) -> Optional[float]:
        """获取个股在 date 的收盘价，若缺值则回退到最近可用价格。"""
        df = self._daily_cache.get(code)
        if df is None:
            return None
        date_str = str(date)
        if date_str in df.index:
            return float(df.loc[date_str, "close"])
        # 回退：查找 date 之前最近 10 个交易日的价格
        mask = df.index <= date_str
        subset = df.loc[mask]
        if subset.empty:
            return None
        return float(subset["close"].iloc[-1])

    def get_multiple_prices(self, codes: List[str],
                            date: Union[str, int]) -> Dict[str, float]:
        """批量获取多只股票在 date 的收盘价。"""
        result = {}
        for code in codes:
            price = self.get_price(code, date)
            if price is not None:
                result[code] = price
        return result

    def get_trading_days(self) -> List[str]:
        return self._trading_days

    # ═══════════════════════════════════════════════════
    # 7. 过滤函数（对应聚宽 filter_* 函数）
    # ═══════════════════════════════════════════════════

    def filter_st_stock(self, codes: List[str], date: str) -> List[str]:
        """过滤 ST / *ST / 退市 股票。"""
        # 根据 Tushare stock_basic 判断
        self._ensure_stock_basic()
        valid = []
        for code in codes:
            row = self._stock_basic_cache[
                self._stock_basic_cache["ts_code"] == code]
            if row.empty:
                continue
            name = str(row.iloc[0]["name"])
            if "ST" in name or "*" in name or "退" in name:
                continue
            valid.append(code)
        return valid

    def filter_new_stock(self, codes: List[str], date: str,
                         min_days: int = 365) -> List[str]:
        """过滤次新股（上市不足 min_days 天）。"""
        self._ensure_stock_basic()
        date_dt = datetime.strptime(date, "%Y%m%d")
        valid = []
        for code in codes:
            list_date = self.get_list_date(code)
            if list_date is None:
                continue
            try:
                list_dt = datetime.strptime(list_date, "%Y%m%d")
            except ValueError:
                list_dt = datetime.strptime(list_date, "%Y-%m-%d")
            if (date_dt - list_dt).days >= min_days:
                valid.append(code)
        return valid

    def filter_limitup_limitdown(self, codes: List[str], date: str,
                                  is_position: List[str] = None) -> List[str]:
        """
        过滤涨停/跌停股票。
        简化版：用当日收盘接近涨跌停（±10%）来判断。
        """
        positions = set(is_position or [])
        valid = []
        for code in codes:
            df = self.get_history(code, 1, date)
            if df is None or df.empty:
                continue
            close = float(df["close"].iloc[-1])
            open_p = float(df["open"].iloc[-1])
            high = float(df["high"].iloc[-1])
            low = float(df["low"].iloc[-1])
            # 涨停判定: 最高价 == 收盘价 且 涨幅接近10%
            if code not in positions:
                prev = self.get_history(code, 2, date)
                if prev is not None and len(prev) >= 2:
                    prev_close = float(prev["close"].iloc[-2])
                    if prev_close > 0:
                        pct = (close - prev_close) / prev_close
                        # 涨停（涨超9.5%）且无法买入
                        if pct >= 0.095 and close >= high * 0.99:
                            continue
                        # 跌停（跌超-9.5%）且无法卖出
                        if pct <= -0.095 and close <= low * 1.01:
                            continue
            valid.append(code)
        return valid

    def filter_high_price(self, codes: List[str], date: str,
                          max_price: float = 20.0,
                          positions: List[str] = None) -> List[str]:
        """过滤股价高于 max_price 的股票（持仓股除外）。"""
        positions = set(positions or [])
        valid = []
        for code in codes:
            price = self.get_price(code, date)
            if price is None:
                continue
            if price <= max_price or code in positions:
                valid.append(code)
        return valid

    def __repr__(self):
        return (f"StockDataFetcher(prices={len(self._daily_cache)}, "
                f"financial_quarters={list(self._financial_cache.keys())}, "
                f"trading_days={len(self._trading_days)})")


# ════════════════════════════════════════════════════════════════
# 简易测试
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== StockDataFetcher 测试 ===")
    sf = StockDataFetcher()

    # 测试指数成分股
    codes_300 = sf.fetch_index_constituents("000300.XSHG")
    print(f"沪深300: {len(codes_300)} 只")

    # 测试财务数据
    sf.fetch_all_financials(["20250331"])

    # 测试行业
    if codes_300:
        industry = sf.get_industry(codes_300[0], "20250501")
        print(f"{codes_300[0]} 行业: {industry}")
