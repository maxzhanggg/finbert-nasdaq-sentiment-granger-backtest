# finbert-nasdaq-sentiment-granger-backtest
A quantitative analysis pipeline that uses FinBERT to analyze news sentiment for Nasdaq (QQQ), validates causality via Granger test, and backtests a contrarian trading strategy based on sentiment signals.


# 《基于FinBERT大模型的纳斯达克情绪量化分析》
## A Quantitative Analysis of Nasdaq Using FinBERT Sentiment

---

## 1. 引言 / Introduction
### 1.1 研究背景与个人动机 / Background & Personal Motivation
作为一名美股交易者、量化爱好者，同时也是香港科技大学（HKUST）的学生，我在实盘交易和模拟比赛中反复观察到一个现象：当财报超预期、市场一片乐观时，股价反而常常“利好出尽”开始下跌；而在市场恐慌、情绪冰点时，却往往是绝佳的买入时机。在期权交易中，这种情绪驱动的波动对买卖时点的影响尤为显著。

这让我深刻意识到：**情绪是市场中最大的噪音，也是最容易被利用的信号源**。如果能在未来的量化模型中有效识别并剔除情绪的干扰，甚至反其道而行之，或许能获得超额收益。因此，我希望通过本研究，量化分析 AI 狂潮下的纳斯达克市场情绪，验证“背离情绪、反向交易”是否能跑赢大盘。

As a U.S. stock trader, quantitative enthusiast, and a student at the Hong Kong University of Science and Technology (HKUST), I have repeatedly observed a pattern in live trading and simulation competitions: when earnings exceed expectations and market sentiment is overwhelmingly bullish, stock prices often "sell the news" and decline. Conversely, during periods of panic and extreme pessimism, the market often presents excellent buying opportunities. In options trading, the impact of this sentiment-driven volatility on entry and exit timing is particularly pronounced.

This has led me to a profound realization: **sentiment is the greatest noise in the market, yet also the most exploitable signal source**. If I can effectively identify and filter out sentiment interference in future quantitative models, or even trade against it, I might be able to generate excess returns. Therefore, this study aims to quantify market sentiment in the Nasdaq during the AI boom and test whether a contrarian strategy, trading against sentiment, can outperform the market.

### 1.2 问题提出 / Research Question
这些 AI 相关新闻情绪，究竟是股价的“先行指标”，还是市场噪音？能否通过 NLP 技术量化这种情绪，并验证其与股价的因果关系？

Do AI-related news sentiments act as a leading indicator of stock prices, or are they just market noise? Can we quantify this sentiment using NLP and validate its causal relationship with stock returns?

### 1.3 核心发现预览 / Key Findings Preview
情绪数据确实能显著预测股价（P < 0.05），但市场往往表现为“反向指标”——情绪过热时股价反而易回调。

Sentiment data can significantly predict stock prices (P < 0.05), but the market often exhibits a "contrarian pattern": prices tend to correct after sentiment becomes overly bullish.

---

## 2. 数据与方法 / Data & Methodology
### 2.1 多源数据获取 / Multi-source Data Acquisition
| 数据类型 / Data Type | 数据源 / Data Source | 技术挑战与解决方案 / Technical Challenges & Solutions |
|----------------------|----------------------|-----------------------------------------------------|
| 市场数据 / Market Data | yfinance (QQQ, ^VXN) | 无核心壁垒，重点是时间维度对齐（美东时间）。<br>No major barriers; focus on time alignment to US Eastern Time. |
| 微观情绪数据 / Micro Sentiment | Google News | 反爬虫限制（Top 100 / IP 封禁）：采用「时间切片 + 随机休眠」策略，获取 2023–2025 年数千条历史新闻标题。<br>Anti-scraping restrictions: Implemented time-slicing and random delays to fetch thousands of historical headlines from 2023–2025. |
| 宏观情绪数据 / Macro Sentiment | GDELT | 全球新闻 Tone 值清洗，与美股交易日匹配。<br>Cleaned global news Tone values and aligned them with U.S. trading days. |

### 2.2 NLP 模型选择：HKUST FinBERT / NLP Model Choice: HKUST FinBERT
作为HKUST的学生，我优先选择了本校 Yi Yang 团队开发的 `yiyanghkust/finbert-tone` 模型（而非普通 BERT），核心原因：
- 金融领域预训练，精准识别“Bearish（利空）”“Bullish（利好）”等金融专属语义；
  Pre-trained on financial text, it accurately identifies domain-specific semantics like "Bearish" and "Bullish".
- 输出 -1（负面）~ 1（正面）的连续情感分值，适配量化分析需求；
  Outputs a continuous sentiment score from -1 (negative) to 1 (positive), suitable for quantitative analysis.
- 模型由HKUST团队研发，更贴合中文语境下的国际金融文本分析场景。
  Developed by the HKUST team, it is more suitable for international financial text analysis in Chinese contexts.

### 2.3 数据清洗与对齐 / Data Cleaning & Alignment
1. 时区统一：UTC 时间转换为**美东时间**，匹配美股交易时段；
   Timezone unification: Converted UTC timestamps to US Eastern Time to align with U.S. trading hours.
2. 交易日归属：下午 4:00 后发布的新闻归入下一个交易日（模拟真实交易员视角）；
   Trading day assignment: News published after 4:00 PM ET was assigned to the next trading day (simulating a trader’s perspective).
3. 缺失值处理：无新闻日期用 `ffill` 向前填充（假设情绪具有延续性）。
   Missing value handling: Forward-filled (`ffill`) sentiment scores for days without news (assuming sentiment persistence).

---

## 3. 实证分析结果 / Empirical Results
### 3.1 可视化分析 / Visualization
![价格与情绪双轴图 / Price vs. Sentiment Dual-axis Chart](fig1_price_sentiment.png)
*图1解读 / Interpretation: 红线（情绪）达到局部最高点时，蓝线（QQQ 价格）往往随后回调；情绪低谷时，股价反而易反弹。*
*When the red line (sentiment) peaks, the blue line (QQQ price) often corrects afterward; when sentiment hits a trough, prices tend to rebound.*

### 3.2 统计学验证 / Statistical Validation
#### 3.2.1 相关性分析 / Correlation Analysis
| 指标 / Metric | QQQ 日收益率 / QQQ Daily Returns | AI 新闻情绪值 / AI News Sentiment | ^VXN 波动率 / ^VXN Volatility |
|---------------|----------------------------------|-----------------------------------|-------------------------------|
| AI 新闻情绪值 / AI News Sentiment | -0.09 | 1 | 0.07 |
| ^VXN 波动率 / ^VXN Volatility | 0.12 | 0.07 | 1 |

*核心结论 / Key Insight: AI 新闻情绪与 QQQ 收益率呈 **-0.09 负相关**，验证了“利好出尽是利空”的市场特征。*
*AI news sentiment shows a **-0.09 negative correlation** with QQQ returns, confirming the market pattern of "buy the rumor, sell the news".*

#### 3.2.2 格兰杰因果检验 / Granger Causality Test
- 原假设 / Null Hypothesis: 滞后 1 天的 AI 情绪**不能**预测 QQQ 收益率；
  Lagged 1-day AI sentiment **cannot** predict QQQ returns.
- 检验结果 / Test Result: $P\text{-value} = 0.0232$（< 0.05），拒绝原假设；
  $P\text{-value} = 0.0232$ (< 0.05), rejecting the null hypothesis.
- 结论 / Conclusion: **滞后 1 天的 AI 情绪显著预测 QQQ 收益率**，证明舆论对次日股价有引导作用。
  **Lagged 1-day AI sentiment significantly predicts QQQ returns**, confirming that public opinion influences next-day stock prices.

---

## 4. 策略回测与讨论 / Strategy Backtest & Discussion
### 4.1 回测表现 / Backtest Performance
![策略对比资金曲线 / Strategy vs. Market Equity Curve](fig2_strategy_backtest.png)
*图2 / Figure 2: 反向交易策略（情绪热做空 / 情绪冷做多）vs 买入持有策略资金曲线；注：反向策略有效（有正向收益波动），但未跑赢 2023–2025 单边牛市的大盘。*
*Contrarian strategy (short on bullish sentiment / long on bearish sentiment) vs. buy-and-hold strategy; Note: The contrarian strategy was effective (positive return volatility) but did not outperform the broad market during the 2023–2025 bull run.*

### 4.2 深度洞察 / Deep Insights
1. 策略未跑赢的核心原因：2023–2025 是超级单边牛市，“反向策略”本质是“对抗贝塔”，牛市中空头收益天然受限；
   Core reason for underperformance: The 2023–2025 period was a strong one-sided bull market; a contrarian strategy inherently fights against beta, limiting short-side returns in a bull market.
2. 情绪因子的真实价值：不适合单独做交易信号，但可作为**风控指标**（情绪过热时减仓，而非清仓做空）。
   True value of sentiment factors: Not suitable as a standalone trading signal, but useful as a **risk control indicator** (reduce positions when sentiment is overly bullish, rather than going net short).

---

## 5. 结论 / Conclusion
### 5.1 核心总结 / Core Summary
作为HKUST学生，基于本校研发的FinBERT模型完成的量化分析表明：NLP量化的 AI 新闻情绪是有效的 Alpha 来源，能显著预测纳斯达克股价走势，但需警惕“反向特征”，不可盲目追随情绪交易。
As an HKUST student, the quantitative analysis completed using the FinBERT model developed by my university shows that AI news sentiment quantified via NLP is a valid source of alpha, significantly predicting Nasdaq price movements, but caution is needed due to its contrarian nature—do not blindly follow sentiment.

### 5.2 局限性 / Limitations
- 数据仅覆盖 2023–2025 年，样本集中在牛市，缺乏熊市 / 震荡市验证；
  Data only covers 2023–2025, a bull market sample, lacking validation in bear or sideways markets.
- 未纳入其他因子（如技术指标、宏观经济数据）。
  Other factors (e.g., technical indicators, macroeconomic data) were not incorporated.

### 5.3 未来展望 / Future Work
构建“情绪 + 趋势”双因子模型：结合均线、MACD 等技术指标，让情绪因子作为风控补充，而非单一交易信号。
Develop a "sentiment + trend" dual-factor model: Incorporate technical indicators like moving averages and MACD, using sentiment as a risk control supplement rather than a standalone signal.
