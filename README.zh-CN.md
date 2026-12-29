# Liar Dice Playground · 大话骰

**与智能体交手，复盘不完美信息博弈中的决策。**

[English](README.md) · [在线对局](https://ziyao-lin.github.io/Liar-Dice/) · [本地体验](#开始体验) · [实验结果](#实验结果) · [研究环境](#研究环境)

大话骰是一个关于推断和虚张声势的游戏：你知道自己的骰子，却不知道对手的骰子。叫点表达整桌骰子的匹配数量，对手必须加叫或开盅。

本项目将原有的多智能体强化学习环境扩展成可直接体验的浏览器游戏，允许玩家选择规则、挑战真实策略，并从每一步行动者的视角复盘。

## 开始体验

**[直接在线体验](https://ziyao-lin.github.io/Liar-Dice/)**，或下载仓库并在浏览器中直接打开 [site/index.html](site/index.html)。页面自包含，对局无需安装依赖、联网、登录、API Key 或 GPU。

- 两套规则：经典大话骰、港式大话骰；双人，每人五颗骰子。
- 三种智能体：概率策略、调优概率策略、PPO 学习策略。经典规则的 PPO 是跨规则动作投影，并非在经典规则上重新训练。
- 局后复盘：逐步查看智能体实际持有的骰子、当时的叫点、选择的动作和决策信息，可导出 JSON。
- 智能体展厅：按规则展示真实评估结果。

## 实验结果

| 规则 | 智能体 | 对随机策略 | 对概率策略 |
| --- | --- | ---: | ---: |
| 经典 | 调优概率 | 97.0% | 54.8% |
| 经典 | 概率策略 | 95.5% | 50.0% |
| 经典 | 跨规则 PPO | 94.8% | 28.5% |
| 港式 | 调优概率 | 99.0% | 62.5% |
| 港式 | 概率策略 | 98.3% | 49.8% |
| 港式 | PPO 学习策略 | 97.0% | 24.3% |

每组 400 局。经典使用成对发牌、交换座位；港式规则策略与 PPO 使用不同留出集合。未决局计入胜率分母。PPO 为模仿初始化后训练 16,384 步的检查点。调优概率策略并非神经网络。完整口径见[实验说明](docs/playground.md#evaluation)。

## 研究环境

原 Python 项目保留 PettingZoo AEC 风格的博弈环境、DQN、PPO、自博弈、奖励设计、合法动作掩码、规则和模型评估，以及可选 LLM 对手。

Python 3.12 CPU 快速体验：

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python offline_eval.py --games 200 --seed 42
python -m unittest discover -s tests -v
```

网页重新打包：`python -m playground.browser.export --out site`，无需安装 Python 第三方包。

[实验指南](docs/experiments.md) · [网页与策略说明](docs/playground.md) · [Agent 指引](AGENTS.md)

## 贡献者

原 Liar-Dice 游戏环境和强化学习工程由 [ziyao-lin](https://github.com/ziyao-lin) 与 [Gracivio](https://github.com/Gracivio) 共同开发。Playground 是在原项目上后续扩展的交互展示。原仓保留完整提交历史。

## 许可证

[MIT](LICENSE) · [第三方资产与分发说明](THIRD_PARTY_NOTICES.md)
