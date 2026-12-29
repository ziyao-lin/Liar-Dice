"""Independent paired-seat evaluation for explicitly named trained checkpoints."""
import argparse
import json
from pathlib import Path
import torch
from agents.basic_agent import ProbabilisticBasicAgent
from playground.policy import LearnedPolicy
from playground.train import assess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=400)
    p.add_argument("--seed", type=int, default=920001)
    args = p.parse_args()
    if args.games <= 0 or args.games % 2:
        p.error("games must be a positive even number")
    torch.set_num_threads(1)
    results = {label: assess(LearnedPolicy(path), args.games, args.seed)
               for label, path in args.checkpoint}
    results["probability rule"] = assess(ProbabilisticBasicAgent("probability", 2), args.games, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seed":args.seed, "cap":200, "games_per_matchup":args.games,
                                    "results":results}, indent=2)+"\n")


if __name__ == "__main__":
    main()
