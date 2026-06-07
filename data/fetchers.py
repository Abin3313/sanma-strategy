"""
Tushare Pro / 本地CSV / mx-data 数据获取模块
============================================
统一的 ETF 日线数据获取接口，支持三种数据源：
- Tushare Pro API（远程）
- 本地 CSV/Parquet（离线）
- mx-data 东方财富妙想API（远程）

所有 Fetcher 实现统一的接口：
- fetch_all(codes, start_date, end_date)
- get_trading_days() -> List[str]
- get_price(code, date) -> Optional[float]
- get_history(code, count, end_date) -> Optional[pd.DataFrame]
- get_multiple_prices(codes, date) -> Dict[str, float]
"""

import os
import sys
import pickle
import time
import math
import hashlib
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import tushare as ts

# 数据缓存目录（位于本层目录下）
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

# 数据存储目录（原始 CSV/Parquet 文件）
DATA_STORAGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_storage"
)


class TushareDataFetcher:
    """
    基于 Tushare Pro 获取 ETF 日线数据，全量缓存于内存。
    - __init__ 时用 token 初始化 api
    - fetch_all() 批量拉取所有 ETF 数据
    - 后续 get_history / get_price / get_trading_days 走缓存
    """

    def __init__(self, token: str, max_retries: int = 3, retry_delay: float = 1.0):
        self.pro = ts.pro_api(token)
        self._max_retries = max_retries
        self._retry_delay = retry_delay

        # 缓存：{ts_code: pd.DataFrame(index=trade_date, columns=[open,high,low,close,vol,...])}
        self._daily_cache: Dict[str, pd.DataFrame] = {}
        # 交易日列表
        self._trading_days: List[str] = []

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def fetch_all(self, codes: List[str], start_date: str, end_date: str,
                  force_refresh: bool = False) -> None:
        """
        批量拉取 ETF 日线数据，存入缓存。
        优先从本地磁盘缓存加载（.cache/ 目录），不存在时调用 API。
        codes:          Tushare 格式代码列表，如 ["159995.SZ", "562590.SH"]
        start_date:     YYYYMMDD
        end_date:       YYYYMMDD
        force_refresh:  是否强制刷新（忽略磁盘缓存）
        """
        cache_key = f"etf_{start_date}_{end_date}.pkl"
        cache_path = os.path.join(CACHE_DIR, cache_key)

        # ── 尝试从磁盘加载 ──
        if not force_refresh and os.path.exists(cache_path):
            print(f"从本地缓存加载: {cache_path}")
            with open(cache_path, "rb") as f:
                data = pickle.load(f)
            self._daily_cache = data["daily_cache"]
            self._trading_days = data["trading_days"]
            print(f"缓存加载完成：{len(self._daily_cache)} 只 ETF, "
                  f"{len(self._trading_days)} 个交易日")
            return

        # ── API 拉取 ──
        print(f"正在拉取 {len(codes)} 只 ETF 数据（{start_date} ~ {end_date}）...")
        os.makedirs(CACHE_DIR, exist_ok=True)
        for idx, code in enumerate(codes):
            df = self._fetch_single(code, start_date, end_date)
            if df is not None and not df.empty:
                self._daily_cache[code] = df
            if (idx + 1) % 10 == 0:
                print(f"  进度: {idx + 1}/{len(codes)}")
            time.sleep(0.3)  # 限速保护（免费版 200 次/分，安全间隔 0.3s）

        # 合并所有日期生成交易日历
        all_dates = set()
        for df in self._daily_cache.values():
            all_dates.update(df.index.tolist())
        self._trading_days = sorted(all_dates)

        # ── 保存到磁盘 ──
        with open(cache_path, "wb") as f:
            pickle.dump({
                "daily_cache": self._daily_cache,
                "trading_days": self._trading_days,
            }, f)
        print(f"数据加载完成：{len(self._daily_cache)} 只 ETF, "
              f"{len(self._trading_days)} 个交易日 → 已缓存到 {cache_path}")

    def get_trading_days(self) -> List[str]:
        """返回已缓存的交易日列表（升序）。"""
        return self._trading_days

    def get_price(self, code: str, date: Union[str, int]) -> Optional[float]:
        """获取某只 ETF 在指定交易日的收盘价。"""
        df = self._daily_cache.get(code)
        if df is None:
            return None
        date = str(date)
        if date not in df.index:
            return None
        return float(df.loc[date, "close"])

    def get_history(self, code: str, count: int, end_date: Union[str, int]) -> Optional[pd.DataFrame]:
        """
        获取某只 ETF 截至 end_date 的最多 count 条日线记录。
        返回 DataFrame，包含 close / vol 等列，按日期升序排列。
        如果数据不足 count 条，返回全部可用数据。
        """
        df = self._daily_cache.get(code)
        if df is None or df.empty:
            return None
        end_date = str(end_date)
        # 筛选截至 end_date 的数据
        mask = df.index <= end_date
        subset = df.loc[mask]
        if subset.empty:
            return None
        # 取最后 count 行
        return subset.iloc[-count:]

    def get_multiple_prices(self, codes: List[str], date: Union[str, int]) -> Dict[str, float]:
        """批量获取多只 ETF 在指定日期的收盘价。"""
        result = {}
        for code in codes:
            price = self.get_price(code, date)
            if price is not None:
                result[code] = price
        return result

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _fetch_single(self, code: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """拉取单只 ETF 日线，自动重试。"""
        for attempt in range(self._max_retries):
            try:
                df = self.pro.daily(ts_code=code, start_date=start, end_date=end)
                if df is None or df.empty:
                    # ETF 可能在 fund_daily 里（部分商品/跨境 ETF）
                    df = self.pro.fund_daily(ts_code=code, start_date=start, end_date=end)
                if df is not None and not df.empty:
                    df = df.rename(columns={"vol": "volume"})
                    df["trade_date"] = df["trade_date"].astype(str)
                    df.set_index("trade_date", inplace=True)
                    df.sort_index(inplace=True)
                    # 确保必要列存在
                    for col in ["close", "volume"]:
                        if col not in df.columns:
                            return None
                    return df
                return None
            except Exception as e:
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay)
                    continue
                print(f"  ! 无法获取 {code}: {e}")
                return None
        return None


class LocalCsvDataFetcher:
    """
    从本地 data_storage/ 加载 ETF 数据（CSV/Parquet）。
    与 TushareDataFetcher 接口兼容，可被回测引擎直接使用。
    """

    def __init__(self, data_dir: str = None):
        self._data_dir = data_dir or DATA_STORAGE_DIR
        self._daily_cache: Dict[str, pd.DataFrame] = {}
        self._trading_days: List[str] = []
        self._cache_key = ""  # 用于判断缓存是否需要刷新

    # ------------------------------------------------------------------
    # 磁盘缓存（避免重复解析CSV和重复调用Tushare API）
    # ------------------------------------------------------------------

    def _cache_path(self) -> str:
        """返回当前缓存文件的路径。"""
        os.makedirs(CACHE_DIR, exist_ok=True)
        return os.path.join(CACHE_DIR, f"local_etf_{self._cache_key}.pkl")

    def _save_cache(self) -> None:
        """将内存数据持久化到磁盘。"""
        if not self._daily_cache:
            return
        path = self._cache_path()
        with open(path, "wb") as f:
            pickle.dump({
                "daily_cache": self._daily_cache,
                "trading_days": self._trading_days,
            }, f)
        print(f"  💾 数据已缓存 → {path}")

    def _try_load_cache(self) -> bool:
        """尝试从磁盘恢复缓存。成功返回 True。"""
        if not self._cache_key:
            return False
        path = self._cache_path()
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._daily_cache = data["daily_cache"]
        self._trading_days = data["trading_days"]
        print(f"  📂 从缓存读取: {len(self._daily_cache)} 只 ETF, "
              f"{len(self._trading_days)} 个交易日")
        return True

    def fetch_all(self, codes: List[str],
                  start_date: str = "20210101", end_date: str = "20251021") -> None:
        """
        从本地 CSV 加载 ETF 日线数据。
        自动合并 data_storage/ 目录下的 CSV 文件。
        优先尝试磁盘缓存，不存在时解析 CSV 并保存缓存。
        """
        # 设置缓存键（日期 + ETF列表hash，区分不同ETF池）
        code_hash = hashlib.md5("".join(sorted(codes)).encode()).hexdigest()[:8]
        self._cache_key = f"{start_date}_{end_date}_{code_hash}"
        if self._try_load_cache():
            return

        csv_files = ["深圳1.CSV", "上证1.CSV"]
        all_parts = []
        for fname in csv_files:
            fpath = os.path.join(self._data_dir, fname)
            if not os.path.exists(fpath):
                print(f"  跳过 {fname}（文件不存在）")
                continue
            df = pd.read_csv(fpath, encoding="gbk", low_memory=False,
                             dtype={"代码": str, "日期": str})
            # 只保留策略关注的 ETF
            df = df[df["代码"].isin(codes)]
            all_parts.append(df)

        # ── 补充：扫描单个ETF补充CSV（如 501018_SH.CSV） ──
        for code in codes:
            safe_name = code.replace(".", "_")
            sup_path = os.path.join(self._data_dir, f"{safe_name}.CSV")
            if not os.path.exists(sup_path):
                continue
            df_sup = pd.read_csv(sup_path, encoding="gbk", low_memory=False,
                                 dtype={"代码": str, "日期": str})
            if not df_sup.empty:
                all_parts.append(df_sup)

        if not all_parts:
            print(f"  ❌ 未找到任何本地数据文件（{self._data_dir}/）")
            return

        raw = pd.concat(all_parts, ignore_index=True)

        # 数据清洗
        raw.replace("--", np.nan, inplace=True)

        # 筛选日期范围
        raw = raw[(raw["日期"] >= start_date) & (raw["日期"] <= end_date)]
        raw.drop_duplicates(subset=["代码", "日期"], keep="last", inplace=True)

        # 按代码分组，构建缓存
        for code in codes:
            sub = raw[raw["代码"] == code].copy()
            if sub.empty:
                continue
            # 按日期排序
            sub.sort_values("日期", inplace=True)
            # 转数值
            for col in ["收盘价(元)", "成交量(份)"]:
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
            # 剔除无价格行
            sub = sub.dropna(subset=["收盘价(元)"])
            if sub.empty:
                continue
            # 构建标准格式（与 TushareDataFetcher 兼容）
            idx = pd.Index(sub["日期"].values, name="trade_date")
            clean = pd.DataFrame({
                "close": sub["收盘价(元)"].values.astype(float),
                "volume": sub["成交量(份)"].values.astype(float),
                "open": pd.to_numeric(sub["开盘价(元)"], errors="coerce").fillna(0).values,
                "high": pd.to_numeric(sub["最高价(元)"], errors="coerce").fillna(0).values,
                "low": pd.to_numeric(sub["最低价(元)"], errors="coerce").fillna(0).values,
            }, index=idx)
            self._daily_cache[code] = clean

        # 交易日历
        all_dates = set()
        for df in self._daily_cache.values():
            all_dates.update(df.index.tolist())
        self._trading_days = sorted(all_dates)

        print(f"本地数据加载完成：{len(self._daily_cache)}/{len(codes)} 只 ETF, "
              f"{len(self._trading_days)} 个交易日")
        self._save_cache()

    def get_trading_days(self) -> List[str]:
        return self._trading_days

    def get_price(self, code: str, date: Union[str, int]) -> Optional[float]:
        """获取 ETF 在 date 的收盘价，若缺值则回退到最近可用价格。"""
        df = self._daily_cache.get(code)
        if df is None:
            return None
        date_str = str(date)
        if date_str in df.index:
            return float(df.loc[date_str, "close"])
        mask = df.index <= date_str
        subset = df.loc[mask]
        if subset.empty:
            return None
        return float(subset["close"].iloc[-1])

    def get_history(self, code: str, count: int, end_date: Union[str, int]) -> Optional[pd.DataFrame]:
        df = self._daily_cache.get(code)
        if df is None or df.empty:
            return None
        end_date = str(end_date)
        mask = df.index <= end_date
        subset = df.loc[mask]
        if subset.empty:
            return None
        return subset.iloc[-count:]

    def get_multiple_prices(self, codes: List[str], date: Union[str, int]) -> Dict[str, float]:
        result = {}
        for code in codes:
            price = self.get_price(code, date)
            if price is not None:
                result[code] = price
        return result

    # ------------------------------------------------------------------
    # Tushare 增量补齐
    # ------------------------------------------------------------------

    def extend_from_tushare(self, token: str, target_end_date: str) -> None:
        """
        用 Tushare API 补齐本地数据缺失的最近交易日。
        自动识别本地数据的最近日期，只拉取缺失区间。
        """
        if not self._daily_cache:
            print("  ⚠ 本地无数据，请先运行 fetch_all()")
            return

        # 找到本地数据的最近日期
        latest_local = "00000000"
        for df in self._daily_cache.values():
            if not df.empty and df.index[-1] > latest_local:
                latest_local = df.index[-1]

        if latest_local >= target_end_date:
            print(f"  本地数据已包含到 {target_end_date}，无需补齐")
            return

        fetch_start = str(int(latest_local) + 1)  # 次日开始
        print(f"  本地数据截止 {latest_local}，从 Tushare 补齐 {fetch_start} ~ {target_end_date}...")

        import tushare as ts
        pro = ts.pro_api(token)

        codes = list(self._daily_cache.keys())
        updated_count = 0
        for idx, code in enumerate(codes):
            if idx > 0 and idx % 10 == 0:
                print(f"    补齐进度: {idx}/{len(codes)}")
            for attempt in range(3):
                try:
                    df = pro.daily(ts_code=code, start_date=fetch_start, end_date=target_end_date)
                    if df is None or df.empty:
                        df = pro.fund_daily(ts_code=code, start_date=fetch_start, end_date=target_end_date)
                    if df is not None and not df.empty:
                        df = df.rename(columns={"vol": "volume"})
                        df["trade_date"] = df["trade_date"].astype(str)
                        df.set_index("trade_date", inplace=True)
                        df.sort_index(inplace=True)
                        # 合并到缓存
                        existing = self._daily_cache[code]
                        merged = pd.concat([existing, df[~df.index.isin(existing.index)]])
                        merged.sort_index(inplace=True)
                        # 去重（同一日期只保留一个）
                        merged = merged[~merged.index.duplicated(keep="last")]
                        self._daily_cache[code] = merged
                        updated_count += 1
                    break
                except Exception as e:
                    if "频率超限" in str(e):
                        time.sleep(2.0)  # 限速等待
                        continue
                    break
            time.sleep(0.35)  # 限速保护

        # 更新交易日历
        all_dates = set()
        for df in self._daily_cache.values():
            all_dates.update(df.index.tolist())
        self._trading_days = sorted(all_dates)

        latest_new = max(d for d in self._trading_days if d <= target_end_date)
        print(f"  补齐完成：{updated_count}/{len(codes)} 只更新, "
              f"数据延伸至 {latest_new}")
        self._save_cache()


class MxDataFetcher:
    """
    基于 mx-data（东方财富妙想API）获取 ETF 日线数据。
    接口与 LocalCsvDataFetcher / TushareDataFetcher 兼容。
    无需 Token，通过自然语言查询获取数据。
    """

    def __init__(self):
        self._daily_cache: Dict[str, pd.DataFrame] = {}
        self._trading_days: List[str] = []

        # 延迟加载 mx-data 模块
        mx_path = "/Users/apple/mx-data"
        if mx_path not in sys.path:
            sys.path.insert(0, mx_path)
        from mx_data import MXData as _MXData
        self._mx_cls = _MXData
        self._mx = self._mx_cls()

    def fetch_all(self, codes: List[str],
                  start_date: str = "20210101", end_date: str = "20260604") -> None:
        """批量获取 ETF 日线数据。"""
        print(f"正在通过 mx-data 获取 {len(codes)} 只 ETF 数据...")

        for idx, code in enumerate(codes):
            df = self._fetch_single(code, start_date, end_date)
            if df is not None and not df.empty:
                self._daily_cache[code] = df
            if (idx + 1) % 5 == 0:
                print(f"  进度: {idx + 1}/{len(codes)}")

        # 交易日历
        all_dates = set()
        for df in self._daily_cache.values():
            all_dates.update(df.index.tolist())
        self._trading_days = sorted(all_dates)

        print(f"mx-data加载完成：{len(self._daily_cache)}/{len(codes)} 只 ETF, "
              f"{len(self._trading_days)} 个交易日")

    def _fetch_single(self, code: str, start: str, end: str) -> Optional[pd.DataFrame]:
        """获取单只 ETF 日线。"""
        from data.mx_adapter import query_etf_klines
        df = query_etf_klines(code, start, end)
        if df is None or df.empty:
            return None
        # 设置索引为 trade_date
        df = df.set_index("date")
        df.index.name = "trade_date"
        # 补齐可能缺失的列
        for col in ["open", "high", "low", "amount"]:
            if col not in df.columns:
                df[col] = 0.0
        return df

    def get_trading_days(self) -> List[str]:
        return self._trading_days

    def get_price(self, code: str, date: Union[str, int]) -> Optional[float]:
        """获取 ETF 在 date 的收盘价，若缺值则回退到最近可用价格。"""
        df = self._daily_cache.get(code)
        if df is None:
            return None
        date_str = str(date)
        if date_str in df.index:
            return float(df.loc[date_str, "close"])
        mask = df.index <= date_str
        subset = df.loc[mask]
        if subset.empty:
            return None
        return float(subset["close"].iloc[-1])

    def get_history(self, code: str, count: int, end_date: Union[str, int]) -> Optional[pd.DataFrame]:
        df = self._daily_cache.get(code)
        if df is None or df.empty:
            return None
        end_date = str(end_date)
        mask = df.index <= end_date
        subset = df.loc[mask]
        if subset.empty:
            return None
        return subset.iloc[-count:]

    def get_multiple_prices(self, codes: List[str], date: Union[str, int]) -> Dict[str, float]:
        result = {}
        for code in codes:
            price = self.get_price(code, date)
            if price is not None:
                result[code] = price
        return result


# 简单测试
if __name__ == "__main__":
    from config.config import ETF_CODES
    print("测试本地数据加载...")
    fetcher = LocalCsvDataFetcher()
    fetcher.fetch_all(ETF_CODES, "20210101", "20251021")
    print(f"交易日: {len(fetcher.get_trading_days())}")
    print(f"159995.SZ 2025-10-21: {fetcher.get_price('159995.SZ', '20251021')}")
    print("\n测试 mx-data 加载...")
    mx = MxDataFetcher()
    mx.fetch_all(["159995.SZ", "518880.SH"], "20251001", "20251031")
    print(f"交易日: {len(mx.get_trading_days())}")
    print(f"159995.SZ 2025-10-31: {mx.get_price('159995.SZ', '20251031')}")
