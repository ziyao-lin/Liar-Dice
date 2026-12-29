"""Seeded, checkpoint-free evaluation of the existing Liar-Dice policies."""
import argparse
import json
from pathlib import Path

from agents.baseline_agents import RandomAgent, ConservativeAgent, AggressiveAgent
from agents.basic_agent import ProbabilisticBasicAgent
from env import Challenge, LiarDiceEnv
from utils import get_legal_actions

POLICIES = {
    "random": RandomAgent,
    "conservative": ConservativeAgent,
    "aggressive": AggressiveAgent,
    "probabilistic": ProbabilisticBasicAgent,
}


def make_agent(name, player_id, seed):
    cls = POLICIES[name]
    if name == "random":
        return cls(player_id, 2, seed=seed)
    return cls(player_id, 2)


def play_round(env, agents, seed, max_turns):
    """Play one real round; a cap is an unfinished round, not a win."""
    env.reset(seed=seed)
    challenges = 0
    illegal_actions = 0
    for turn in range(1, max_turns + 1):
        player = env.agent_selection
        observation = env.observe(player)
        action = agents[player].get_action(observation)
        illegal_actions += int(action not in get_legal_actions(observation, env.num_players))
        challenges += int(isinstance(action, Challenge))
        env.step(action)
        if all(env.terminations.values()):
            loser = next(p for p, reward in env.rewards.items() if reward == -1)
            return loser, turn, challenges, illegal_actions
    return None, max_turns, challenges, illegal_actions


def evaluate(policy, opponent, games, seed, max_turns=200):
    if games <= 0 or games % 2 or max_turns <= 0:
        raise ValueError("games must be a positive even number; max_turns must be positive")
    env = LiarDiceEnv(num_players=2)
    wins = losses = unfinished = turns = challenges = illegal = 0
    # Pair identical deals with swapped policy seats; each policy has its own RNG.
    for index in range(games):
        deal_seed = seed + index // 2
        seat = f"player_{index % 2}"
        other = f"player_{1 - index % 2}"
        agents = {
            seat: make_agent(policy, seat, deal_seed * 2),
            other: make_agent(opponent, other, deal_seed * 2 + 1),
        }
        loser, length, calls, violations = play_round(env, agents, deal_seed, max_turns)
        wins += int(loser == other)
        losses += int(loser == seat)
        unfinished += int(loser is None)
        turns += length
        challenges += calls
        illegal += violations
    return {
        "policy": policy, "opponent": opponent, "games": games,
        "wins": wins, "losses": losses, "unfinished": unfinished,
        "win_rate": wins / games, "mean_turns": turns / games,
        "challenge_rate": challenges / turns, "illegal_actions": illegal,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=200, help="Even number per matchup (two swapped seats per deal)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--policy", choices=POLICIES, default="random")
    parser.add_argument("--opponents", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--json", type=Path, help="Write the report to this JSON file")
    args = parser.parse_args()
    if args.games <= 0 or args.games % 2 or args.max_turns <= 0 or not 0 <= args.seed <= 2**32 - args.games:
        parser.error("use positive even --games, positive --max-turns, and a compatible nonnegative --seed")
    results = [evaluate(args.policy, opponent, args.games, args.seed, args.max_turns)
               for opponent in args.opponents]
    print(f"Policy: {args.policy} | games per matchup: {args.games} | seed: {args.seed} | cap: {args.max_turns}")
    print(f"{'Opponent':<16} {'Wins':>6} {'Losses':>6} {'Open':>6} {'Win %':>7} {'Turns':>7} {'Illegal':>7}")
    for row in results:
        print(f"{row['opponent']:<16} {row['wins']:>6} {row['losses']:>6} {row['unfinished']:>6} "
              f"{row['win_rate']:>6.1%} {row['mean_turns']:>7.2f} {row['illegal_actions']:>7}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "num_players": 2, "dice_per_player": 5, "seed": args.seed,
            "max_turns": args.max_turns, "seat_protocol": "paired deals, swapped policy seats",
            "results": results,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
