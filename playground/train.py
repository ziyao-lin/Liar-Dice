"""Bounded CPU PPO cultivation with rule and historical-policy opponents.

Run from the project root. Checkpoints and evaluation evidence stay in runs/.
Evaluation uses raw game outcomes; no training rewards or hidden dice enter inference.
"""
import argparse
import json
from pathlib import Path
import time
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from env import LiarDiceEnv
from offline_eval import make_agent, play_round
from rl_specialized.training.env_wrappers import OpponentPool, LiarDiceSelfPlayEnv
from rl_specialized.training.masked_policy import MaskedActorCriticPolicy
from rl_specialized.networks.policy_network import make_default_policy_kwargs, PolicyNetConfig
from playground.policy import LearnedPolicy

OPPONENTS = ("random", "conservative", "aggressive", "probabilistic")


def assess(policy, games, seed):
    result = {}
    env = LiarDiceEnv(num_players=2)
    for name in OPPONENTS:
        wins = losses = unfinished = illegal = turns = 0
        for i in range(games):
            seat, other = f"player_{i % 2}", f"player_{1-i % 2}"
            deal = seed + i // 2
            loser, length, _, bad = play_round(
                env, {seat: policy, other: make_agent(name, other, deal * 2 + 1)}, deal, 200)
            wins += loser == other
            losses += loser == seat
            unfinished += loser is None
            illegal += bad
            turns += length
        result[name] = dict(wins=wins, losses=losses, unfinished=unfinished,
                            games=games, win_rate=wins/games, illegal_actions=illegal,
                            mean_turns=turns/games)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=32768, help="Multiple of 8192")
    p.add_argument("--games", type=int, default=200, help="Even games per evaluation matchup")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--imitation", action="store_true", help="Warm start from existing probability rule")
    args = p.parse_args()
    if args.steps <= 0 or args.steps % 8192 or args.games <= 0 or args.games % 2:
        p.error("steps must be a positive multiple of 8192; games must be positive and even")
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    pool = OpponentPool(2)
    pool.add_rule(4, 3)
    pool.add_rule(2, 2)
    pool.add_prob_rule(0.25, 0.60)
    pool.add_prob_rule(0.45, 0.75)
    env = gym.wrappers.TimeLimit(LiarDiceSelfPlayEnv(
        pool, dense_shaping=False, early_challenge_min_raises=0,
        early_challenge_penalty=0, guess_step_bonus=0), max_episode_steps=100)
    model = PPO(MaskedActorCriticPolicy, env, policy_kwargs=make_default_policy_kwargs(
        PolicyNetConfig(features_dim=64, pi_hidden=64, vf_hidden=64)),
        n_steps=1024, batch_size=128, n_epochs=4, learning_rate=0.0005,
        ent_coef=0.01, seed=args.seed, device="cpu", verbose=0)
    evidence = {"training_seed": args.seed, "evaluation_seed": 900001,
                "seat_protocol": "paired deals, swapped seats", "evaluation_cap": 200,
                "training_cap_learner_steps": 100,
                "reward": "original terminal +1/-1; no shaping",
                "selection": "argmax legal policy probabilities", "device": "cpu",
                "snapshots": []}
    start = time.monotonic()
    if args.imitation:
        from playground.imitation import warm_start
        evidence["warm_start"] = warm_start(model, seed=args.seed + 1)
    try:
        for steps in range(0, args.steps + 1, 8192):
            if steps:
                model.learn(total_timesteps=8192, reset_num_timesteps=False)
            path = args.out / f"ppo-{steps}.zip"
            model.save(path)
            stats = assess(LearnedPolicy(model=model), args.games, evidence["evaluation_seed"])
            row = {"steps": steps, "checkpoint": path.name, "matchups": stats,
                   "elapsed_seconds": round(time.monotonic()-start, 2),
                   "opponent_usage": dict(pool.usage_stats)}
            evidence["snapshots"].append(row)
            (args.out / "evaluation.json").write_text(json.dumps(evidence, indent=2)+"\n")
            print(steps, {k: v["win_rate"] for k,v in stats.items()}, flush=True)
            if steps and steps != args.steps:
                pool.add_policy(str(path), device="cpu")
                pool.set_rule_ratio(0.75)
    finally:
        env.close()


if __name__ == "__main__":
    main()
