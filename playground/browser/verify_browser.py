"""Reference cross-runtime audit. No training or external service required."""
import argparse,json,math,subprocess
from pathlib import Path
import numpy as np
import torch
from env import LiarDiceEnv, Challenge, Guess
from agents.basic_agent import ProbabilisticBasicAgent
from utils import get_legal_actions
from playground.game import describe, independent_probability
from playground.policy import LearnedPolicy
from playground.classic import observe, belief, ClassicRule, ClassicPPO
from playground.classic_probe import game_for

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    rng=np.random.default_rng(48127)
    assets=json.loads(a.assets.read_text())
    policy=LearnedPolicy(a.checkpoint)
    projected=ClassicPPO(a.checkpoint)
    base=dict(theta_challenge=.25,target_raise=.60,max_extra_raise=2)
    tuned=assets['tuned']
    cases=[]
    def labels(dist):return [dict(action=describe(x),probability=float(p)) for x,p in dist]
    for i in range(160):
        env=LiarDiceEnv(num_players=2);env.reset(seed=54000+i)
        for t in range(12):
            if all(env.terminations.values()):break
            seat=env.agent_selection;obs=env.observe(seat)
            legal=get_legal_actions(obs,2);history=[dict(seat=j,action=describe(b)) for j,b in obs['game_round_history']]
            v=dict(rule='hong-kong',n=5,hand=env.player_hands[seat].tolist(),seat=int(seat[-1]),last=describe(obs['last_guess']) if obs['last_guess'] else None,history=history)
            row=dict(v=v,legal=[describe(x) for x in legal],
                     truth=[independent_probability(obs,x) for x in legal],
                     rule=describe(ProbabilisticBasicAgent(seat,2,**base).get_action(obs)),
                     tuned=describe(ProbabilisticBasicAgent(seat,2,**tuned).get_action(obs)),
                     ppo=labels(policy.distribution(obs)),
                     encoding=policy.encoder.encode_observation(obs).tolist())
            cases.append(row)
            # Sample random bid, favor low counts to expose varied reachable histories.
            bids=[x for x in legal if isinstance(x,Guess)]
            if not bids or (t>2 and rng.random()<.22):action=Challenge()
            else: action=bids[int(rng.integers(min(14,len(bids))))] if rng.random()<.5 else bids[int(rng.integers(len(bids)))]
            env.step(action)
    for n in (5,):
        game=game_for(n,6)
        for i in range(150):
            s=game.new_initial_state()
            while s.is_chance_node():
                actions,probs=zip(*s.chance_outcomes());s.apply_action(int(rng.choice(actions,p=probs)))
            for t in range(12):
                if s.is_terminal():break
                v=observe(s,n,6)
                def label(x):return describe(ClassicPPO.guess(v,x))
                browser=dict(rule='classic',n=n,hand=[1 if x==6 else x+1 for x in v.hand],seat=v.seat,last=label(v.bids[-1]) if v.bids else None,history=[dict(seat=j%2,action=label(x)) for j,x in enumerate(v.bids)])
                row=dict(v=browser,legal=[label(x) for x in v.legal],truth=[belief(v,x) if x!=v.challenge else None for x in v.legal], rule=label(next(iter(ClassicRule(**base).distribution(v)))),tuned=label(next(iter(ClassicRule(**tuned).distribution(v)))))
                row['ppo']=[dict(action=label(x),probability=p) for x,p in projected.probabilities(v).items()]
                cases.append(row)
                bids=[x for x in v.legal if x!=v.challenge]
                action= v.challenge if not bids or t>2 and rng.random()<.22 else int(rng.choice(bids[:min(12,len(bids))] if rng.random()<.6 else bids))
                s.apply_action(action)
    script=Path(__file__).with_name('verify_browser.cjs')
    subprocess.run(['node',str(script),str(a.assets)],input=json.dumps(cases),text=True,check=True)
if __name__=='__main__':main()
