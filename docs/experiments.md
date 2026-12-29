# Experiments and interfaces

[Home](../README.md) · [中文](../README.zh-CN.md) · [DQN historical notes](legacy-notes.zh-CN.md) · [PPO historical notes](../rl_specialized/README.md)

## Environment contract

Each reset deals independent private hands to all players and selects an opening seat. An episode is **one bidding round**, ending on a challenge or illegal bid, not a sequence of elimination rounds. A challenge against a true bid penalizes the challenger; a false bid penalizes the bidder. The loser receives −1, every other player receives +1, and the round terminates for all. Thus the raw game is zero-sum for two players, not for arbitrary player counts. Before resolution, rewards are zero. In a PettingZoo-style `agent_iter()` loop, consume terminal rewards with `last()` and step `None` for dead agents.

| Bidding mode | Counted dice | Face order |
| --- | --- | --- |
| Wild / 飞 | Target face plus all ones (cannot bid face 1) | 2 < 3 < 4 < 5 < 6 |
| Exact / 斋 | Target face only | 2 < 3 < 4 < 5 < 6 < 1 |

Opening count must exceed player count; subsequent bids in the same mode raise count, or raise face at equal count. Wild → exact requires at least ceil(old count / 2); exact → wild requires at least twice the previous count. The existing rules permit cross-mode cycles, so evaluation needs a finite turn cap. No claim of universal termination is made.

### Observations and actions

- `observe(player)` returns only that player's dice histogram, public game metadata, most recent bid and history. The encoded bid/history fields are alongside legacy object fields. The history-length argument clips only the visible history, not the internal history.
- `get_action_mask(observation)` uses the supplied observation. `action_to_object(id)` converts an ID into an action. Pass the action object to `step`; ID 0 is challenge (masked at the opening).
- The full two-player, five-dice action space has 121 slots: 1 challenge plus 2 modes × 10 counts × 6 faces. Some slots are always or temporarily masked. The specialized mapping begins at count 3, yielding 97 slots; it deliberately excludes certain low-count bids otherwise legal after a mode switch. Keep mappings stable when loading checkpoints.
- `LiarDiceEnv` inherits PettingZoo `AECEnv` and supports its turn/dead-step workflow, but does not expose a strict Gymnasium-compatible raw observation/action pair. The raw observation includes dataclasses and extra keys, and `step` accepts objects rather than sampled discrete IDs. Full PettingZoo generic API conformance is not asserted.
- `rl_specialized/training/env_wrappers.py` exposes the Gymnasium single-agent interface with vector observations, a discrete action ID, and an action mask. Opponents are advanced inside the wrapper. DQN uses its own state and action representation.

Explicit `reset(seed=N)` seeds the environment's private random stream; subsequent unseeded resets continue that stream. The change from a shared NumPy RNG corrects interference between different environments, but can change older unseeded training trajectories.

## Offline baseline

Run from the repository root:

```bash
python -m pip install -r requirements.txt
python offline_eval.py --games 200 --seed 42 --json runs/random.json
python offline_eval.py --policy probabilistic --games 200 --seed 42 --json runs/probabilistic.json
```

Each focal policy faces the existing random, conservative, aggressive and probabilistic policies. The benchmark uses two seats, five dice each, paired deals (seeds 42–141) with swapped seats per deal, separate random-policy streams by role, and a 200-turn cap. Each matchup has 200 attempted rounds. Reversed focal/opponent experiments are separate runs (role-specific randomness), not required to be complementary.

| Policy vs opponent | Wins | Losses | Unfinished | Mean turns |
| --- | ---: | ---: | ---: | ---: |
| Random vs random | 103 | 97 | 0 | 5.24 |
| Random vs conservative | 5 | 195 | 0 | 2.58 |
| Random vs aggressive | 0 | 200 | 0 | 2.74 |
| Random vs probabilistic | 7 | 193 | 0 | 2.73 |
| Probabilistic vs random | 192 | 8 | 0 | 2.75 |
| Probabilistic vs conservative | 164 | 28 | 8 | 10.36 |
| Probabilistic vs aggressive | 93 | 102 | 5 | 7.51 |
| Probabilistic vs probabilistic | 100 | 100 | 0 | 3.69 |

See [random.json](results/random.json) and [probabilistic.json](results/probabilistic.json) for exact counts and floating-point metrics. Win rate is wins / all attempted rounds, mean turns includes capped rounds, and challenge rate is challenges / total actions across both policies. Each action is compared with the existing legal-action enumerator before it is executed. All 1,600 rounds used actual dice and actual rule policies, not a synthetic fixture of outcome labels. These fixed-seed experiments illustrate behavior, not a statistically independent performance estimate or an optimality claim.

## Training dependencies

Use a dedicated Python 3.12 environment. The core pins are in [requirements.txt](../requirements.txt); [requirements-rl.txt](../requirements-rl.txt) adds PyTorch, SB3, progress and TensorBoard dependencies. On Linux CPU, install the CPU wheel first to avoid pulling CUDA libraries:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-rl.txt
```

For CUDA or macOS, choose the platform-appropriate PyTorch 2.5.1 installation, then install the remaining dependencies. Only Linux CPU was verified for this candidate.

The optional LLM opponent requires `python -m pip install 'openai>=1,<3'` and a separately configured compatible provider API (historically DashScope). It is not needed for any offline or RL smoke recipe; use `--include-llm` only when intending real external calls. Missing credentials may trigger the existing fallback policy, which must not be reported as model inference. W&B logging is also optional, disabled by default.

## DQN

The training entry is [train.py](../train.py). The model implements a factorized Q-value grid, action legality masks, Double DQN, n-step transitions, target-network updates, a heuristic/frozen-policy mixture, and configurable potential-based shaping.

A deliberately tiny training run (fresh experiment tag):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python train.py --num_episodes 2 --rounds_per_episode 6 --max_steps_per_episode 30 --batch_size 4 --warmup_steps 0 --opponent_type heuristic --exp_tag portfolio-smoke --save_model_freq 2
python evaluator.py --model-dir models/portfolio-smoke --num-games 20 --json
```

This trains and reloads a small checkpoint; its score is not a trained-model benchmark. Set a separate `--exp_tag` for subsequent experiments, and do not overwrite useful checkpoint directories. For training defaults and ablation choices, run `python train.py --help` or `python run_dqn_ablations.py --help`. For the original implementation rationale, see [historical DQN notes](legacy-notes.zh-CN.md).

## PPO

The PPO paths share the player-specific mappings, numeric history encoder and masked actor–critic network. Rule-opponent training uses `LiarDiceSingleAgentEnv`; self-play uses `LiarDiceSelfPlayEnv`, a pool of rule opponents and saved-policy snapshots, scheduled opponent selection and training reward shaping. The self-play trainer normalizes observations (not rewards) and excludes the action mask from normalization.

For bounded CPU verification of both existing trainers, including checkpoint creation:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.ppo_smoke --out runs/portfolio-ppo-smoke
python -m rl_specialized.evaluator --model-path runs/portfolio-ppo-smoke/ppo.zip --num-games 20 --no-llm --json
```

The smoke script uses one 32-transition rollout per trainer and a smaller network. It requires a new output directory. To run longer original training experiments:

```bash
python -m rl_specialized.training.train_specialized --num_players 2 --timesteps 100000 --device cpu
python -m rl_specialized.training.train_selfplay --num_players 2 --timesteps 400000 --snapshot_freq 20000 --device cpu
```

The trainers may round timesteps up to a full rollout. For trained model assessment, match original player count, dice count, history, mappings and preprocessing. The legacy self-play checkpoint evaluator does not restore the training VecNormalize statistics, so raw checkpoint scores are not evidence of faithful normalized self-play evaluation. The non-normalized rule-opponent PPO checkpoint is used in the verified evaluator example above. Do not compare shaped training returns directly to unshaped game win rates.

Both checkpoint evaluators currently implement head-to-head matches only. Their JSON output includes win, loss and unfinished counts; an unfinished round is not a win. Load only checkpoints you trust. The original course repository did not track raw model checkpoints or original run logs. The later browser playground includes only a numeric PPO actor export and its separate bounded evaluation evidence; this is not the historical course training record.

## Verification

Candidate tested 2026-12-28 on Linux, CPU, Python 3.12.16, NumPy 1.26.4, Gymnasium 1.1.1, PettingZoo 1.25.0; optional PyTorch 2.5.1+cpu and SB3 2.6.0. Baseline source was GitHub commit `5d786b6c190fb6c61d614d6e97ed6b36ee524b10`.

| Scope | Acceptance evidence |
| --- | --- |
| Core-only installation | Fresh isolated venv, 7 core regression tests (2 optional tests skipped); seed, hidden hands, history, full/specialized masks, terminal rewards, malformed bids, policy edges and capped results |
| Offline evaluations | 8 × 200 real rounds, 0 illegal actions, 13 unfinished; JSON regenerated in core-only venv |
| DQN | 2 training episodes × 6 rounds, checkpoint saved; evaluator read checkpoint and completed four × 20 attempted matches |
| PPO (rule opponents) | 32 environment transitions, 10 optimization epochs; checkpoint saved; evaluator completed four × 20 attempted matches |
| PPO (self-play) | 32 environment transitions, one optimization epoch; two snapshots at 16 and 32 transitions; completed with original trainer |
| Checkpoint evaluator cap | 2 targeted regressions for a legal cross-mode cycle in both evaluators; 9/9 tests passed with optional RL dependencies |

Core smoke can run without torch, SB3, API SDK or checkpoint. Run the tests after installing optional RL dependencies to also exercise the checkpoint evaluators. Short training and checkpoint smoke runs validate wiring only; no full training replication, GPU tests, general PettingZoo conformance, long-horizon self-play performance, or provider API calls were attempted.

## Source map and further work

| Concern | Source |
| --- | --- |
| Game logic, terminal rewards and public observation | [env.py](../env.py), [utils.py](../utils.py) |
| Baseline policies | [agents/](../agents/) |
| DQN network and learning | [DQN_agent.py](../agents/DQN_agent.py), [DQN_train.py](../train/DQN_train.py) |
| PPO actions, state and network | [action_spaces/](../rl_specialized/action_spaces/), [utils/](../rl_specialized/utils/), [networks/](../rl_specialized/networks/) |
| PPO wrappers and self-play | [training/](../rl_specialized/training/) |
| New offline baseline | [offline_eval.py](../offline_eval.py) |
| Regression checks | [tests/](../tests/) |

The original detailed notes remain available in [Chinese DQN notes](legacy-notes.zh-CN.md) and [PPO notes](../rl_specialized/README.md). Use those as historical design rationale rather than verified release claims.
