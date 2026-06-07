"""
mx-data（东方财富妙想API）ETF数据适配器
=========================================
通过自然语言查询获取ETF日线行情数据。
作为 Tushare 的补充/替代数据源。
"""

import re
import sys
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# 加载 mx-data 模块
MX_DATA_PATH = "/Users/apple/mx-data"
if MX_DATA_PATH not in sys.path:
    sys.path.insert(0, MX_DATA_PATH)

from mx_data import MXData


def _clean_value(v: str) -> float:
    """清洗中文数值字符串，如 '1.74元' → 1.74, '3.59亿股' → 359000000"""
    if v is None or v == '--':
        return np.nan
    v = str(v).strip()
    # 去除中文字符（保留亿、万、元等前的数字）
    multiplier = 1
    if '亿' in v:
        multiplier = 1e8
    elif '万' in v:
        multiplier = 1e4
    # 提取数字
    num_str = re.sub(r'[^\d.\-]', '', v.split('亿')[0].split('万')[0])
    try:
        return float(num_str) * multiplier
    except (ValueError, TypeError):
        return np.nan


def query_etf_klines(
    code: str,
    start_date: str,
    end_date: str,
    max_retries: int = 3
) -> Optional[pd.DataFrame]:
    """
    通过 mx-data API 获取ETF日K线数据。

    参数:
        code: ETF代码，如 '159995.SZ' 或 '159995'
        start_date: YYYYMMDD 或 YYYY-MM-DD
        end_date: YYYYMMDD 或 YYYY-MM-DD

    返回:
        DataFrame，列: date, open, close, high, low, volume, amount
        date 格式: YYYYMMDD
        失败返回 None
    """
    # 格式化日期
    sd = start_date.replace('-', '')
    ed = end_date.replace('-', '')
    sd_fmt = f"{sd[:4]}-{sd[4:6]}-{sd[6:8]}"
    ed_fmt = f"{ed[:4]}-{ed[4:6]}-{ed[6:8]}"

    # 去掉交易所后缀
    code_clean = code.replace('.SZ', '').replace('.SH', '').replace('.XSHE', '').replace('.XSHG', '')

    # 多种问法提高成功率
    queries = [
        f"{code_clean} {sd_fmt}至{ed_fmt}日K线数据 开盘价 收盘价 最高价 最低价 成交量 成交额",
        f"{code_clean} {sd_fmt}到{ed_fmt}的日线行情",
        f"{code_clean}从{sd_fmt}到{ed_fmt}每日行情(日K线)",
    ]

    mx = MXData()

    for q in queries:
        for attempt in range(max_retries):
            try:
                result = mx.query(q)
            except Exception as e:
                continue

            if not result.get('success'):
                continue

            tables, _, _, _ = MXData.parse_result(result)

            # 找包含开盘价或收盘价的表
            for table in tables:
                rows = table.get('rows', [])
                if not isinstance(rows, list) or len(rows) == 0:
                    continue

                row0 = rows[0]
                if not isinstance(row0, dict):
                    continue

                # 检查是否包含价格字段
                has_price = any(k in str(row0.keys()) for k in ['开盘价', '收盘价'])
                if not has_price:
                    continue

                # 解析为 DataFrame
                records = []
                for row in rows:
                    rec = {}
                    for key, val in row.items():
                        key_str = str(key).strip()
                        if key_str == 'date' or '日期' in key_str or '时间' in key_str:
                            # 日期处理：去掉"(日)"后缀
                            d = str(val).replace('(日)', '').replace('(周)', '').replace('(月)', '').strip()
                            rec['date'] = d.replace('-', '')
                        else:
                            rec[key_str] = _clean_value(val)
                    if 'date' in rec and any(k in rec for k in ['开盘价', '收盘价']):
                        records.append(rec)

                if not records:
                    continue

                df = pd.DataFrame(records)
                df = df.sort_values('date').reset_index(drop=True)

                # 标准化列名
                col_map = {
                    '日期': 'date', '时间': 'date',
                    '开盘价': 'open', '收盘价': 'close',
                    '最高价': 'high', '最低价': 'low',
                    '成交量': 'volume', '成交额': 'amount',
                    '开盘': 'open', '收盘': 'close',
                    '最高': 'high', '最低': 'low',
                    '成交': 'volume',
                }
                # 只映射存在的列
                rename = {k: v for k, v in col_map.items() if k in df.columns}
                df = df.rename(columns=rename)

                # 确保基本列存在
                if 'date' not in df.columns or 'close' not in df.columns:
                    continue

                return df

    return None


def batch_fetch_etfs(
    codes: List[str],
    start_date: str,
    end_date: str
) -> Dict[str, pd.DataFrame]:
    """
    批量获取ETF日线数据。
    返回: {code: DataFrame}
    """
    result = {}
    total = len(codes)
    for i, code in enumerate(codes):
        df = query_etf_klines(code, start_date, end_date)
        if df is not None and not df.empty:
            result[code] = df
        if (i + 1) % 5 == 0:
            print(f"  mx-data进度: {i+1}/{total}")
    return result


# 测试
if __name__ == "__main__":
    df = query_etf_klines("159995.SZ", "20251008", "20251015")
    if df is not None:
        print(f"✅ 成功: {len(df)} 行")
        print(df[['date', 'open', 'close', 'high', 'low', 'volume']].to_string())
    else:
        print("❌ 失败")
