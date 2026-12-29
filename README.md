# Liar Dice Playground

**Play against AI agents. Explore how they decide under imperfect information.**

[中文](README.zh-CN.md) · [Play online](https://ziyao-lin.github.io/Liar-Dice/) · [Play locally](#play) · [Agent results](#agent-results) · [Research environment](#research-environment)

Liar's Dice is a game of bluffing and inference: you know your own dice, but not your opponent's. A bid claims how many dice of a given face are on the table. The opponent must raise the bid or challenge it.

This playground brings a multi-agent reinforcement learning environment into an interactive browser experience. Choose a rule set, challenge a real policy, and revisit each decision from the acting player's perspective.


## Play

**[Play in your browser](https://ziyao-lin.github.io/Liar-Dice/)**, or open [site/index.html](site/index.html) in any modern browser after downloading the repository. The HTML is self-contained; no account, API key, internet connection, server, Python installation or GPU is needed for gameplay.

- **Two rule families:** Classic and Hong Kong style (wild/exact bidding), with five dice per player.
- **Three opponents:** a probability rule, a tuned probability rule, and a trained PPO policy. The Classic version of PPO uses an explicit action-space projection, rather than a policy trained on Classic.
- **Decision replay:** after a round, see what each player actually observed, the previous bid, chosen action, dice-only estimates, and (for PPO) masked action probabilities. Export the replay as JSON.
- **Agent Gallery:** compare real evaluation results for each rule family.

English and Simplified Chinese are supported. The interface works on desktop and narrow screens.

## Agent results

| Rule set | Agent | vs. random | vs. probability rule |
| --- | --- | ---: | ---: |
| Classic | Tuned rule | 97.0% | 54.8% |
| Classic | Probability rule | 95.5% | 50.0% |
| Classic | PPO · projected | 94.8% | 28.5% |
| Hong Kong style | Tuned rule | 99.0% | 62.5% |
| Hong Kong style | Probability rule | 98.3% | 49.8% |
| Hong Kong style | Learned PPO | 97.0% | 24.3% |

400 attempted rounds per matchup. Classic uses paired deals and swapped policy seats. Hong Kong rule-fit and PPO results use different held-out sets; unfinished rounds remain in the denominator. The trained PPO checkpoint is the imitation-initialized 16,384-step actor. The tuned rule is not a neural model. See [evaluation details](docs/playground.md#evaluation) for exact counts, protocols and limitations. These results are not evidence of optimal or human-level play.

## Research environment

The original Python project supplies a turn-based PettingZoo AEC-style imperfect-information environment with private hands, a public action history, legal actions and terminal rewards. It supports:

- DQN with legality masks, Double DQN, n-step returns, reward shaping and curriculum opponents.
- PPO with player-count-specific action spaces, masked actor–critic networks, state-history encoding and self-play.
- Baseline and checkpoint evaluation, with optional LLM opponents.

The browser implements a two-player, five-dice subset. The Python environment remains the authority for the original wild/exact rule variant.

### CPU quick start

Python 3.12, no GPU or API key required. From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python offline_eval.py --games 200 --seed 42
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1`.

The offline evaluation uses actual rule opponents and paired deals. [Experiments and training](docs/experiments.md) documents optional RL dependencies, DQN and PPO smoke recipes, API boundaries and machine-readable baseline results.

### Build and extend the playground

```sh
python -m playground.browser.export --out site
node playground/browser/verify_gallery.cjs playground/browser/assets.json
node playground/browser/verify_replay_view.cjs playground/browser/assets.json
```

The static build requires only Python's standard library; JavaScript verification uses Node.js. The versioned browser actor export contains numeric inference parameters, not a serialized Python checkpoint. No inference service is needed. See [playground architecture and reproduction](docs/playground.md) and [AGENTS.md](AGENTS.md).

## Contributors

The original Liar-Dice environment and learning project was developed by [ziyao-lin](https://github.com/ziyao-lin) and [Gracivio](https://github.com/Gracivio). The browser playground is a later extension of that project. The original Git history is preserved in the upstream repository.

## License

[MIT](LICENSE). See [third-party notices and asset permissions](THIRD_PARTY_NOTICES.md) for component provenance.
