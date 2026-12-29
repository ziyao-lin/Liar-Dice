"""Run bounded Classic compatibility and stock CFR+ checks in CPU only."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pyspiel
from playground.classic import observe, ClassicRule, ClassicPPO, RandomClassic, CFRTable


def game_for(dice, faces):
    return pyspiel.load_game(f"liars_dice(numdice={dice},dice_sides={faces},bidding_rule=reset-face)")


def evaluate(dice, faces, focal, opponent, games, seed):
    game = game_for(dice,faces)
    wins = losses = 0
    turns = 0
    for i in range(games):
        seat = i % 2
        rng = np.random.default_rng(seed+i//2)
        s = game.new_initial_state()
        # Identical chance sequence with policy seats swapped.
        while s.is_chance_node():
            actions,probs = zip(*s.chance_outcomes())
            s.apply_action(int(rng.choice(actions,p=probs)))
        sampling = np.random.default_rng(seed+100000+i)
        while not s.is_terminal():
            p = s.current_player()
            v = observe(s,dice,faces)
            dist = (focal if p==seat else opponent).distribution(v)
            assert set(dist).issubset(v.legal) and np.isclose(sum(dist.values()),1)
            a,pv = zip(*dist.items())
            pv = np.asarray(pv,dtype=float)
            assert np.all(pv>=0)
            s.apply_action(int(sampling.choice(a,p=pv/pv.sum())))
            turns += 1
        r=s.returns()[seat]
        wins += r>0
        losses += r<0
    return dict(games=games,wins=wins,losses=losses,win_rate=wins/games,
                unfinished=games-wins-losses,mean_turns=turns/games,illegal_actions=0)


def solve(dice,faces,iterations,out):
    game=game_for(dice,faces)
    t=time.monotonic()
    solver=pyspiel.CFRPlusSolver(game)
    trace=[]
    for n in range(1,iterations+1):
        solver.evaluate_and_update_policy()
        if n in {1,10,50,100,iterations}:
            exp=pyspiel.exploitability(game,solver.tabular_average_policy())
            trace.append(dict(iterations=n,exploitability=exp,seconds=time.monotonic()-t))
            print(f"{dice}x{faces}: {n} CFR+ iterations, exploitability={exp:.8f}",flush=True)
    policy=solver.tabular_average_policy()
    table=policy.policy_table()
    artifact=dict(algorithm="OpenSpiel CFR+",dice=dice,faces=faces,bidding_rule="reset-face",
                  open_spiel=pyspiel.__version__,trace=trace,information_sets=len(table),policy=table)
    out.write_text(json.dumps(artifact,separators=(",",":"))+"\n")
    return CFRTable(table),{k:v for k,v in artifact.items() if k!="policy"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--games",type=int,default=400)
    ap.add_argument("--iterations",type=int,default=200)
    args=ap.parse_args()
    if args.games<=0 or args.games%2 or args.iterations<=0:
        ap.error("use positive even games, positive iterations")
    args.out.mkdir(parents=True,exist_ok=False)
    rule=ClassicRule()
    tuned=ClassicRule(theta_challenge=.15,target_raise=.6,max_extra_raise=1)
    result={"open_spiel":pyspiel.__version__,"seed":940001,"seat_protocol":"paired deals, swap policy seats","classic_5x6":{}}
    for name,agent in (("adapted_original_rule",rule),("adapted_tuned_rule",tuned)):
        result["classic_5x6"][name]={key:evaluate(5,6,agent,opp,args.games,940001)
                                     for key,opp in (("random",RandomClassic()),("adapted_original_rule",rule))}
    if args.checkpoint:
        import torch
        torch.set_num_threads(1)
        agent=ClassicPPO(args.checkpoint)
        result["classic_5x6"]["projected_original_ppo"]={key:evaluate(5,6,agent,opp,args.games,940001)
                                         for key,opp in (("random",RandomClassic()),("adapted_original_rule",rule))}
        result["ppo_projection"]={"calls":agent.calls,"unsupported_classic_actions_across_calls":agent.restricted_actions,
                                  "checkpoint":str(args.checkpoint),"note":"not fine-tuned; action-space intersection and Classic mask"}
    print("Classic 5x6:",json.dumps(result["classic_5x6"]),flush=True)
    result["classic_mini"]={}
    for faces in (4,6):
        policy,details=solve(1,faces,args.iterations,args.out/f"cfr-1x{faces}.json")
        details["matchups"]={key:evaluate(1,faces,policy,opp,args.games,940001)
                           for key,opp in (("random",RandomClassic()),("adapted_rule",rule))}
        result["classic_mini"][f"1x{faces}"]=details
        (args.out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print("completed",flush=True)

if __name__=="__main__":
    main()
