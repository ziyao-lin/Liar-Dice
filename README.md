# Liar Dice Playground

**Play against AI agents. Replay decisions from their point of view.**

[Ziyao Lin](https://ziyao-lin.github.io/) · [Gracivio](https://github.com/Gracivio)

**[▶ Play online](https://liardice.senyao.org/)** · [Agent results](#agent-results) · [Quick start](#quick-start) · [Experiments](docs/experiments.md) · [简体中文](README.zh-CN.md)

Liar's Dice is a game of bluffing and inference: each player sees only their own dice, yet bids on the total across both hands. Liar Dice Playground brings a PettingZoo multi-agent reinforcement learning environment into the browser, where you can challenge real policies and inspect their decisions under imperfect information.

[![A real Hong Kong-style round against Learned PPO: selecting a bid, the opponent's raise, revealing the dice, the result, and the agent's decision replay.](assets/playground-demo.gif)](https://liardice.senyao.org/)

*One real round against the trained PPO agent, shown as a short sequence of captured screens. Click to play; see the [full decision replay screenshot](assets/decision-replay.png).*

## From play to analysis

- **Play.** Choose Classic or Hong Kong-style rules and a compatible opponent. Each player has five dice. Play in English or Simplified Chinese on desktop or mobile.
- **Replay.** Revisit any move with only the acting player's original information visible. Inspect the bid faced, the chosen action, a dice-only probability estimate and, for PPO, the actual action probabilities. Show the final outcome separately or [export the replay](docs/playground.md#rules-and-policies) as JSON.
- **Compare.** The Agent Gallery exposes measured win rates across the available opponents and rule sets.

For example, in the round above, PPO raised four twos to four threes. The human challenged, but five matching dice made the bid true. The replay reveals the agent's own hand and its 34.5% action probability for the chosen raise—not a 34.5% chance of winning.

## Agent results

Three playable strategies let players compare a binomial-probability baseline, a tuned version of that rule, and a learned PPO actor. The tuned probability strategy performs best on the reported matchups against the probability baseline; the current PPO actor remains weaker on that test.

| Rule set | Strategy | vs. random | vs. probability |
| --- | --- | ---: | ---: |
| Classic | Probability rule | 95.5% | 50.0% |
| Classic | Tuned rule | **97.0%** | **54.8%** |
| Classic | PPO · projected | 94.8% | 28.5% |
| Hong Kong style | Probability rule | 98.3% | 49.8% |
| Hong Kong style | Tuned rule | **99.0%** | **62.5%** |
| Hong Kong style | Learned PPO | 97.0% | 24.3% |

400 attempted rounds per matchup. Classic uses paired deals and swapped seats; the Hong Kong rule-fit and PPO comparisons use separate held-out sets. Unfinished rounds stay in the denominator. The playable PPO actor uses imitation initialization followed by 16,384 training steps; Classic projects that Hong Kong actor onto its legal actions, rather than retraining it. See [evaluation details](docs/playground.md#evaluation) and the [versioned evidence](playground/browser/assets.json) for exact protocols and counts.

## Quick start

### Play offline

[Play online](https://liardice.senyao.org/) or download [the release](https://github.com/ziyao-lin/Liar-Dice/releases/tag/v1.0.0) and open `site/index.html` in a modern browser. All three policies run locally in the browser, without an account, server, API key or GPU.

### Run a real policy evaluation on CPU

Python 3.12. From a fresh checkout:

```bash
git clone https://github.com/ziyao-lin/Liar-Dice.git
cd Liar-Dice
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python offline_eval.py --games 200 --seed 42
```

This runs real rule-policy matchups with paired deals and reports game outcomes. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Research environment

The original Python environment implements turn-based imperfect-information play in the PettingZoo AEC style, with private observations, public bidding history, legal actions and terminal rewards.

- **DQN:** legality masks, Double DQN, n-step returns, reward shaping and curriculum opponents.
- **PPO:** player-count-specific action spaces, masked actor–critic networks, history encoding and self-play.
- **Evaluation:** scripted baselines, checkpoint evaluation and optional LLM opponents.

The browser uses a two-player, five-dice subset; [`env.py`](env.py) remains the rule authority for the original wild/exact variant. The browser actor is a versioned numeric inference export, not a serialized Python checkpoint.

### Reproduce and extend

| Start here | What it covers |
| --- | --- |
| [Experiments and training](docs/experiments.md) | Core and optional RL dependencies, DQN/PPO smoke recipes, baseline results, checkpoint evaluation |
| [Playground architecture and evaluation](docs/playground.md) | Rule semantics, policy export, exact evaluation protocols, training recipes, browser verification |
| [Agent guide](AGENTS.md) | Code entry points, rule invariants and validation requirements |

Run the core tests and rebuild the static application:

```bash
python -m unittest discover -s tests -v
python -m playground.browser.export --out site
node playground/browser/verify_gallery.cjs playground/browser/assets.json
node playground/browser/verify_replay_view.cjs playground/browser/assets.json
```

The static build uses only Python's standard library; the browser checks use Node.js.

## Contributors

The original game environment and reinforcement learning project were developed by [ziyao-lin](https://github.com/ziyao-lin) and [Gracivio](https://github.com/Gracivio). The interactive playground is a later extension, with the original Git history preserved.

## License

[MIT](LICENSE) · [Third-party notices and asset permissions](THIRD_PARTY_NOTICES.md)
