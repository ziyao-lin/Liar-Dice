# Liar Dice Playground · 大话骰

**与智能体交手，再从它的视角复盘。**

[林子垚](https://ziyao-lin.github.io/) · [Gracivio](https://github.com/Gracivio)

**[▶ 在线试玩](https://liardice.senyao.org/)** · [实验结果](#实验结果) · [快速开始](#快速开始) · [实验指南](docs/experiments.md) · [English](README.md)

大话骰是一种关于推断和虚张声势的博弈：玩家只能看到自己的骰子，却要叫出双方骰子中符合某个点数的数量。Liar Dice Playground 将原有的 PettingZoo 多智能体强化学习环境带入浏览器，让玩家直接挑战真实策略，并观察它们在不完美信息下的决策。

[![与 PPO 智能体真实进行的一局港式大话骰：选择叫点、对手加叫、揭盅结算与智能体视角复盘。](assets/playground-demo.gif)](https://liardice.senyao.org/)

*与训练后的 PPO 智能体的一场真实对局，截取关键画面连播。点击画面即可试玩，也可查看[完整复盘截图](assets/decision-replay.png)。*

## 从对局到分析

- **对局。** 选择经典或港式大话骰及相应的对手；双人，每人五颗骰子。支持中英文、桌面与移动端。
- **复盘。** 回到每一步行动，仅展示行动者当时拥有的信息，观察面对的叫点、实际行动、骰面概率估计，以及 PPO 的真实行动概率。可单独揭示最终结果，或将复盘导出为 JSON。
- **比较。** 智能体展厅展示不同规则和对手下的真实评估胜率。

以上面的实际对局为例：PPO 将四个二加叫到四个三，人类选择开盅，但实际上有五颗骰子符合叫点。复盘展示了智能体当时的手牌，以及选择这一加叫的 34.5% 行动概率——而不是 34.5% 的获胜概率。

## 实验结果

目前可体验三种策略：基于二项分布的概率策略、调优概率策略和 PPO 学习策略。在已报告的对概率基线比较中，调优概率策略表现最好，现有 PPO 在这项测试中仍较弱。

| 规则 | 智能体 | 对随机策略 | 对概率策略 |
| --- | --- | ---: | ---: |
| 经典 | 概率策略 | 95.5% | 50.0% |
| 经典 | 调优概率策略 | **97.0%** | **54.8%** |
| 经典 | 跨规则 PPO | 94.8% | 28.5% |
| 港式 | 概率策略 | 98.3% | 49.8% |
| 港式 | 调优概率策略 | **99.0%** | **62.5%** |
| 港式 | PPO 学习策略 | 97.0% | 24.3% |

每组尝试 400 局，经典使用成对发牌、交换座位；港式规则策略与 PPO 使用不同留出集合。未决局计入分母。可玩 PPO 为模仿初始化后训练 16,384 步的策略；经典 PPO 将港式策略投影到经典合法动作空间，并非在经典规则上重新训练。完整口径见[评估说明](docs/playground.md#evaluation)与[版本化实验数据](playground/browser/assets.json)。

## 快速开始

### 离线对局

[在线试玩](https://liardice.senyao.org/) 或下载[正式发布版本](https://github.com/ziyao-lin/Liar-Dice/releases/tag/v1.0.0)，直接用浏览器打开 `site/index.html`。策略在浏览器本地运行，无需账号、服务器、API Key 或 GPU。

### 在 CPU 上运行真实策略评估

Python 3.12。从干净仓库开始：

```bash
git clone https://github.com/ziyao-lin/Liar-Dice.git
cd Liar-Dice
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python offline_eval.py --games 200 --seed 42
```

该命令以成对发牌运行真实规则策略对局并输出胜负情况。Windows PowerShell 的环境激活命令为 `.venv\Scripts\Activate.ps1`。

## 研究环境

原 Python 项目保留 PettingZoo AEC 风格的回合制不完美信息环境、私有观测、公开叫点历史、合法动作与终局奖励。

- **DQN：** 合法动作掩码、Double DQN、n-step return、奖励塑形和课程对手。
- **PPO：** 玩家数量相关动作空间、带掩码的 actor–critic 网络、历史状态编码与自博弈。
- **评估：** 规则基线、检查点评估与可选的 LLM 对手。

浏览器实现双人、五骰子子集；[`env.py`](env.py) 仍是原始飞/斋规则的权威实现。浏览器策略使用版本化数值推理参数，而非 Python 序列化检查点。

### 复现与扩展

| 文档 | 内容 |
| --- | --- |
| [实验指南](docs/experiments.md) | 依赖、DQN/PPO 短运行、基线结果和检查点评估 |
| [网页架构与评估](docs/playground.md) | 规则、策略导出、评估口径、训练与浏览器验证 |
| [Agent 指引](AGENTS.md) | 代码入口、关键不变量与测试要求 |

核心测试与静态网页构建：

```bash
python -m unittest discover -s tests -v
python -m playground.browser.export --out site
node playground/browser/verify_gallery.cjs playground/browser/assets.json
node playground/browser/verify_replay_view.cjs playground/browser/assets.json
```

网页构建仅需 Python 标准库；浏览器验证使用 Node.js。

## 贡献者

原大话骰游戏环境与强化学习工程由 [ziyao-lin](https://github.com/ziyao-lin) 和 [Gracivio](https://github.com/Gracivio) 共同开发。交互 Playground 为后续扩展，原始提交历史完整保留。

## 许可证

[MIT](LICENSE) · [第三方资产与分发说明](THIRD_PARTY_NOTICES.md)
