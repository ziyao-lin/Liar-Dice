"""Use the stock OpenSpiel outcome-sampling solver on the Original rules.

This narrow duck-typed bridge targets the tested Python solver only, not the
full pyspiel Game API. The bridge explicitly supplies independent dice and starter; Original env owns legality,
and terminal resolution. Explicitly cap draws at 200 actions, utility 0.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import pyspiel
from open_spiel.python.algorithms import outcome_sampling_mccfr
from env import LiarDiceEnv
from agents.basic_agent import ProbabilisticBasicAgent


class OriginalGame:
    def __init__(self, cap=200):
        self.cap = cap

    def num_players(self):
        return 2

    def get_type(self):
        return SimpleNamespace(dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL)

    def new_initial_state(self):
        return OriginalState(self.cap)


class OriginalState:
    def __init__(self, cap):
        self.cap=cap
        self.deal=[]
        self.play=[]
        self.env=None

    def is_chance_node(self):
        return len(self.deal)<11

    def is_terminal(self):
        return self.env is not None and (all(self.env.terminations.values()) or len(self.play)>=self.cap)

    def current_player(self):
        if self.is_chance_node(): return -1
        if self.is_terminal(): return -2
        return self.env.agent_name_mapping[self.env.agent_selection]

    def chance_outcomes(self):
        n=6 if len(self.deal)<10 else 2
        return [(a,1/n) for a in range(n)]

    def apply_action(self, action):
        action=int(action)
        if self.is_chance_node():
            self.deal.append(action)
            if not self.is_chance_node():
                self.env=LiarDiceEnv(num_players=2)
                self.env.reset(seed=0)
                for p in range(2):
                    self.env.player_hands[f"player_{p}"]=np.asarray(self.deal[p*5:p*5+5])+1
                starter=f"player_{self.deal[-1]}"
                if self.env.agent_selection!=starter:
                    self.env.agent_selection=self.env._agent_selector.next()
                assert self.env.agent_selection==starter
                self.action_ids={self.env.action_to_object(i):i for i in range(self.env.action_space("player_0").n)}
        else:
            if self.is_terminal(): raise ValueError("terminal")
            raw=self.env.action_to_object(action)
            if action not in self.legal_actions(): raise ValueError("illegal")
            self.env.step(raw)
            self.play.append(action)

    def legal_actions(self):
        obs=self.env.observe(self.env.agent_selection)
        return np.flatnonzero(self.env.get_action_mask(obs)).tolist()

    def information_state_string(self, player_id):
        # Seat, private histogram, public starter and full public history.
        obs=self.env.observe(f"player_{player_id}")
        return f"{player_id}|{','.join(str(int(x)) for x in obs['my_dice_counts'])}|{self.deal[-1]}|{','.join(map(str,self.play))}"

    def player_return(self, player_id):
        return float(self.env.rewards[f"player_{player_id}"]) if all(self.env.terminations.values()) else 0.


def assess(game, solver, games, seed):
    policy=solver.average_policy()
    rule=ProbabilisticBasicAgent("rule",2)
    visits=seen=0
    wins=losses=unfinished=0
    for i in range(games):
        rng=np.random.default_rng(seed+i//2)
        sampling=np.random.default_rng(seed+100000+i)
        state=game.new_initial_state()
        while state.is_chance_node():
            a,p=zip(*state.chance_outcomes())
            state.apply_action(rng.choice(a,p=p))
        seat=i%2
        while not state.is_terminal():
            who=state.current_player()
            if who==seat:
                visits+=1
                seen+=state.information_state_string(who) in solver._infostates
                dist=policy.action_probabilities(state)
                a,p=zip(*dist.items())
                a=int(sampling.choice(a,p=np.asarray(p)/sum(p)))
            else:
                raw=rule.get_action(state.env.observe(state.env.agent_selection))
                a=state.action_ids[raw]
            state.apply_action(a)
        reward=state.player_return(seat)
        wins+=reward>0;losses+=reward<0;unfinished+=reward==0
    return dict(games=games,wins=wins,losses=losses,unfinished=unfinished,win_rate=wins/games,
                decision_visits=visits,known_infoset_visits=seen,coverage=seen/visits if visits else 0,
                unseen_policy="uniform",seed=seed,illegal_actions=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--iterations",type=int,default=1000)
    p.add_argument("--games",type=int,default=400)
    args=p.parse_args()
    if args.games<=0 or args.games%2 or args.iterations<=0:
        p.error("positive even games, positive iterations")
    np.random.seed(42)
    game=OriginalGame()
    solver=outcome_sampling_mccfr.OutcomeSamplingSolver(game)
    start=time.monotonic()
    for i in range(args.iterations):
        solver.iteration()
    result={"algorithm":"stock OpenSpiel Python outcome-sampling MCCFR", "open_spiel":pyspiel.__version__,
            "iterations":args.iterations,"training_trajectories":args.iterations*2,"seed":42,
            "utility":"Original terminal +/-1, 200-action cap utility 0",
            "elapsed_seconds":time.monotonic()-start,"information_sets":len(solver._infostates),
            "heldout_against_original_probability_rule":assess(game,solver,args.games,950001),
            "qualification":"full history, no abstraction; smoke only; unseen information sets uniform"}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
