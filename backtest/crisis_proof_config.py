"""
Crisis-Proof Alpha — A股适配版 策略配置
========================================
基于 Melnyk 2025 SSRN 论文思想，移植到 A 股 ETF 市场。
"""

# ════════════════════════════════════════════════════════════════
# ETF 池（跨资产类别，12只）
# ════════════════════════════════════════════════════════════════

CRISIS_PROOF_POOL = [
    # ── 商品 (Commodities) ──
    ("518880.SH", "黄金ETF"),
    ("159985.SZ", "豆粕ETF"),
    ("159980.SZ", "有色ETF"),
    ("501018.SH", "南方原油"),

    # ── 海外 (Overseas) ──
    ("513100.SH", "纳指ETF"),
    ("513520.SH", "日经ETF"),
    ("513030.SH", "德国ETF"),

    # ── A股宽基 (A-share Broad) ──
    ("510180.SH", "上证180"),
    ("588120.SH", "科创50ETF"),
    ("159915.SZ", "创业板ETF"),

    # ── A股主题 / 港股 (Sector / HK) ──
    ("159995.SZ", "芯片ETF"),
    ("513020.SH", "港股科技"),

    # ── 固收 / 现金替代 (Fixed Income / Cash) ──
    ("511090.SH", "30年国债ETF"),
]

CRISIS_PROOF_CODES = [c for c, _ in CRISIS_PROOF_POOL]
CRISIS_PROOF_NAMES = {c: n for c, n in CRISIS_PROOF_POOL}

# 资产类别分类（用于分析）
ASSET_CATEGORIES = {
    "商品": ["518880.SH", "159985.SZ", "159980.SZ", "501018.SH"],
    "海外": ["513100.SH", "513520.SH", "513030.SH"],
    "A股":  ["510180.SH", "588120.SH", "159915.SZ", "159995.SZ", "513020.SH"],
    "固收": ["511090.SH"],
}

# 沪深300 ETF代码（用于绝对动量过滤，用ETF替代指数以便本地数据获取）
BENCHMARK_ETF = "510300.SH"  # 沪深300ETF
BENCHMARK_NAME = "沪深300ETF"
CASH_ETF = "511090.SH"      # 国债ETF作为现金替代
CASH_NAME = "30年国债ETF"

# ════════════════════════════════════════════════════════════════
# 策略参数
# ════════════════════════════════════════════════════════════════

STRATEGY_PARAMS = {
    # ── DTR 动量参数 ──
    "dtr_weights": [0.50, 0.25, 0.25],       # 短/中/长期权重
    "dtr_lookback_weeks": [8, 16, 32],        # 短/中/长期回溯周数
    "dtr_lookback_days": [40, 80, 160],       # 对应交易日（1周=5天）

    # ── 选股参数 ──
    "top_n": 3,                                # 持有动量最强的N只
    "min_positive_score": True,                # 只选DTR>0的ETF

    # ── 绝对动量过滤 ──
    "abs_momentum_ma_days": 200,               # 沪深300 200日均线
    "abs_momentum_code": BENCHMARK_ETF,        # 基准ETF代码

    # ── 仓位管理（替代自适应杠杆） ──
    "bull_position": 1.0,                      # 牛市满仓
    "bear_position": 1.0,                      # 暂关闭熊市减仓
    "position_etf": CASH_ETF,                  # 减仓时转入的防御ETF

    # ── 风控 ──
    "trailing_stop_pct": 0.0,                  # 暂关闭止损，验证DTR纯选股能力（原10%过紧）
    "volume_filter": False,                    # 是否启用放量过滤（暂关）
}

# ════════════════════════════════════════════════════════════════
# 回测参数
# ════════════════════════════════════════════════════════════════

BACKTEST_PARAMS = {
    "initial_cash": 500_000,
    "commission_rate": 0.0003,    # ETF 通常万分之3
    "tax_rate": 0.000,            # ETF 免印花税
    "slippage": 0.0001,
}
