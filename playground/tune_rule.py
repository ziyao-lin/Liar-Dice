"""Fit parameters of the existing probability-rule policy on a bounded opponent pool.

This is parameter search, not neural RL. Selection and held-out evaluation use
different deal seeds and paired seats. No privileged observations are used.
"""
import argparse
import itertools
import json
from pathlib import Path
from agents.basic_agent import ProbabilisticBasicAgent
from env import LiarDiceEnv
from offline_eval import make_agent, play_round

OPPONENTS = ("random", "conservative", "aggressive", "probabilistic")


def evaluate(params, games, seed):
    env = LiarDiceEnv(num_players=2)
    out = {}
    for opponent in OPPONENTS:
        wins = losses = unfinished = illegal = 0
        for i in range(games):
            deal = seed + i // 2
            p, o = f"player_{i % 2}", f"player_{1-i % 2}"
            policy = ProbabilisticBasicAgent(p, 2, **params)
            loser, _, _, bad = play_round(env, {p: policy, o: make_agent(opponent, o, deal*2+1)}, deal, 200)
            wins += loser == o
            losses += loser == p
            unfinished += loser is None
            illegal += bad
        out[opponent] = {"games": games, "wins": wins, "losses": losses,
                         "unfinished": unfinished, "illegal_actions": illegal, "win_rate": wins/games}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--test-games", type=int, default=400)
    args = p.parse_args()
    if any(n <= 0 or n % 2 for n in [args.games,args.test_games]):
        p.error("game counts must be even and positive")
    candidates = []
    for theta, target, extra in itertools.product([.15,.25,.40,.55,.70],[.4,.6,.8],[1,2]):
        params = dict(theta_challenge=theta, target_raise=target, max_extra_raise=extra)
        matchups = evaluate(params, args.games, 700001)
        score = sum(row["win_rate"] for row in matchups.values())/len(matchups)
        candidates.append({"parameters": params, "selection_win_rate": score, "matchups": matchups})
    selected = max(candidates, key=lambda r: r["selection_win_rate"])
    baseline = dict(theta_challenge=.25, target_raise=.60, max_extra_raise=2)
    result = {"method":"grid search of existing probabilistic policy, not neural RL",
              "selection_seed":700001, "test_seed":910001, "cap":200,
              "seat_protocol":"paired deals, swapped seats", "candidates":candidates,
              "selected": selected["parameters"],
              "heldout": {"tuned":evaluate(selected["parameters"],args.test_games,910001),
                           "original":evaluate(baseline,args.test_games,910001)}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"selected":selected["parameters"],"heldout":result["heldout"]},indent=2))
if __name__=="__main__":
    main()
