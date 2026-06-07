# 聚宽量化策略开发框架

将聚宽（JQData）上的 ETF 轮动策略改造为完全本地可运行的回测框架，支持多种数据源。

## 目录结构

```
聚宽/
│
├── main.py                # 统一回测入口
│
├── config/                # 配置层
│   ├── __init__.py
│   └── config.py          # ETF池、策略参数、回测参数、API Token
│
├── data/                  # 数据层
│   ├── __init__.py
│   ├── fetchers.py        # 三种数据源统一接口
│   └── mx_adapter.py      # 东方财富妙想API适配器
│
├── data_storage/          # 原始数据文件（CSV/Parquet）
│
├── backtest/              # 回测层
│   ├── __init__.py
│   └── engine.py          # 回测引擎 + 组合管理 + 绩效分析
│
├── strategies/            # 策略层
│   ├── __init__.py
│   └── 十五五最新行业ETF.py  # 原始聚宽策略（保留对照）
│
├── visualization/         # 可视化层
│   ├── __init__.py
│   └── chart.py           # 净值曲线、回撤、持仓图表
│
├── notes/                 # 策略笔记/文档
│   ├── 七星高照ETF轮动策略-V1.6.txt
│   ├── 全球股债商ETF轮动.txt
│   ├── 三马策略.txt
│   ├── 五福5.0优化版.txt
│   ├── 养老管家V2.0：全天候进阶版.txt
│   ├── 一字板下引线买入法.txt
│   └── 反向首板低开.txt
│
└── results/               # 回测结果输出
    ├── 十五五/            # 基础回测结果
    └── 十五五_opt/        # 优化后回测结果
```

## 架构分层

```
┌──────────────────────────────────────────────┐
│                  main.py                      │  入口层
│           策略回测调度与结果输出                │
├──────────────────────────────────────────────┤
│  config/config.py                             │  配置层
│  ETF池定义 · 策略参数 · 回测参数              │
├──────────────────────────────────────────────┤
│  data/fetchers.py                             │  数据层
│  TushareDataFetcher                          │
│  LocalCsvDataFetcher  ← 统一接口              │
│  MxDataFetcher                               │
├──────────────────────────────────────────────┤
│  backtest/engine.py                           │  回测层
│  RotationEngine · Portfolio                  │
│  calc_performance · print_performance        │
├──────────────────────────────────────────────┤
│  strategies/                                  │  策略层
│  十五五最新行业ETF.py（原始对照）              │
├──────────────────────────────────────────────┤
│  visualization/chart.py                       │  可视化层
│  四面板图表：净值·回撤·持仓·现金比             │
└──────────────────────────────────────────────┘
```

## 快速开始

### 安装依赖

```bash
pip install tushare pandas numpy scipy matplotlib
```

### 运行回测

```bash
# 默认使用本地 data_storage/ 数据（2021-2025）
python main.py

# 自定义时间区间
python main.py --start 20230101 --end 20241231

# 使用 Tushare API 远程拉取（需联网）
python main.py --remote

# 使用 mx-data 东方财富妙想API
python main.py --mx

# 导出结果到指定目录
python main.py --output ./my_results

# 调试模式（显示详细日志）
python main.py --debug
```

### 数据源选择

| 参数 | 数据源 | 优点 | 缺点 |
|------|--------|------|------|
| (默认) | 本地CSV + Tushare补齐 | 离线可用、速度快 | 需要预先准备CSV |
| `--remote` | Tushare Pro API | 数据最新、完整 | 需要 API Token（已在配置文件） |
| `--mx` | mx-data 东方财富妙想 | 无需 Token | 速度较慢、需要 mx-data 模块 |

## 核心策略逻辑

### 十五五最新行业ETF轮动策略

基于**动量加权回归评分**的 ETF 轮动策略：

1. **ETF池**: 35 只覆盖科技、高端制造、新能源、医药、商品、境外等赛道
2. **动量评分**: 对数价格加权线性回归，计算年化收益率 × R²
3. **风控规则**:
   - 近3日单日跌超5% → 评分归零
   - 放量（当日成交 > 历史均值×2）→ 排除买入 / 强制卖出
   - 同板块最多持仓2只
   - 移动止损（-10%触发）
4. **仓位管理**: 等权持有 N 只（默认 4 只），100% 仓位

### 关键参数

| 参数 | 最优值 | 说明 |
|------|--------|------|
| `stock_sum` | 4 | 同时持有ETF数量 |
| `m_days` | 26 | 动量参考天数 |
| `stop_loss_pct` | 0.10 | 移动止损幅度 |
| `max_per_sector` | 2 | 同板块上限 |
| `volume_threshold` | 2.0 | 放量判定阈值 |

> 配置文件: [config/config.py](config/config.py)

## 扩展指南

### 添加新策略

1. 在 `strategies/` 下新建策略文件，实现回测逻辑
2. 如需复用数据层，直接 `from data.fetchers import LocalCsvDataFetcher`
3. 如需复用回测框架，可继承或调用 `backtest/engine.py` 中的组件

### 添加新数据源

在 `data/fetchers.py` 中实现新的 Fetcher 类，保证实现以下接口：

```python
class MyFetcher:
    def fetch_all(self, codes, start_date, end_date): ...
    def get_trading_days(self) -> List[str]: ...
    def get_price(self, code, date) -> Optional[float]: ...
    def get_history(self, code, count, end_date) -> Optional[pd.DataFrame]: ...
    def get_multiple_prices(self, codes, date) -> Dict[str, float]: ...
```

## 回测结果

当前回测（本地数据 2021-2026）绩效：

- **ETF池**: 35 只标的
- **总收益率**: 与最优参数回测匹配
- **最大回撤**: ~7%
- **夏普比率**: 可查 `results/十五五_opt/trades.csv`

---

> 原始聚宽策略保留在 [strategies/十五五最新行业ETF.py](strategies/十五五最新行业ETF.py) 供对照参考。
