"""OpenSpiel Classic interoperability probe, no second game engine.

OpenSpiel uses the highest face as wild; on the six-sided display this maps
6 -> 1, 1..5 -> 2..6. Its rules are not the Original wild/exact rules.
Agents consume only an immutable private/public observation, not a live state.
"""
from dataclasses import dataclass
from collections import Counter
import numpy as np
from agents.basic_agent import ProbabilisticBasicAgent
from env import Guess, Challenge


@dataclass(frozen=True)
class ClassicView:
    seat: int
    hand: tuple
    bids: tuple
    legal: tuple
    dice_per_player: int
    faces: int
    info_key: str

    @property
    def challenge(self):
        return 2 * self.dice_per_player * self.faces

    def bid(self, action):
        return action // self.faces + 1, action % self.faces + 1


def observe(state, dice_per_player, faces):
    # Canonical OpenSpiel info-state string: own sorted dice, then public bids.
    seat = state.current_player()
    key = state.information_state_string(seat)
    parts = key.split()
    hand = tuple(int(c) for c in parts[0])
    if len(hand) != dice_per_player or any(not 1 <= x <= faces for x in hand):
        raise ValueError("Incompatible OpenSpiel information state")
    bids = tuple((int(x.split("-")[0])-1)*faces + int(x.split("-")[1])-1
                 for x in parts[1:])
    return ClassicView(seat, hand, bids, tuple(state.legal_actions()), dice_per_player, faces, key)


def belief(view, action):
    count, face = view.bid(action)
    owned = sum(x == face or x == view.faces for x in view.hand)
    p = (1 if face == view.faces else 2) / view.faces
    return ProbabilisticBasicAgent._binom_tail(view.dice_per_player, p, count-owned)


class ClassicRule:
    """Reuse the Original threshold and binomial strategy, adapt bid generation."""
    def __init__(self, theta_challenge=.25, target_raise=.60, max_extra_raise=2):
        self.theta, self.target, self.extra = theta_challenge, target_raise, max_extra_raise

    def distribution(self, view):
        bids = [a for a in view.legal if a != view.challenge]
        if not view.bids:
            # Keep the Original opening size where possible; small game opens at 1.
            quantity = 3 if view.dice_per_player >= 2 else 1
            candidates = [a for a in bids if view.bid(a)[0] == quantity]
            action = max(candidates or bids, key=lambda a: (belief(view,a),-a))
        elif belief(view,view.bids[-1]) < self.theta or not bids:
            action = view.challenge
        else:
            last = view.bids[-1]
            last_count, _ = view.bid(last)
            candidates = ([last+1] if last+1 in bids else [])
            for q in range(last_count+1,last_count+self.extra+1):
                available = [a for a in bids if view.bid(a)[0] == q]
                if available:
                    candidates.append(max(available,key=lambda a:(belief(view,a),-a)))
            meets = [a for a in candidates if belief(view,a) >= self.target]
            best = max(candidates,key=lambda a:(belief(view,a),-a)) if candidates else None
            action = min(meets) if meets else (best if best is not None and belief(view,best)>=.35 else view.challenge)
        if action not in view.legal:
            raise RuntimeError("Illegal Classic rule action")
        return {action: 1.0}


class RandomClassic:
    def distribution(self, view):
        return {a:1/len(view.legal) for a in view.legal}


class ClassicPPO:
    """Zero-training checkpoint projection; not an in-distribution RL result."""
    def __init__(self, model_path):
        from playground.policy import LearnedPolicy
        self.policy = LearnedPolicy(model_path)
        self.original_ids = {self.policy.mapping.action_to_object(i): i
                             for i in range(self.policy.model.action_space.n)}
        self.calls = 0
        self.restricted_actions = 0

    @staticmethod
    def guess(view, action):
        if action == view.challenge:
            return Challenge()
        quantity, face = view.bid(action)
        return Guess('斋', quantity, 1) if face == 6 else Guess('飞', quantity, face+1)

    def probabilities(self, view):
        if (view.dice_per_player,view.faces) != (5,6):
            raise ValueError("Original checkpoint only supports 5x6")
        import torch
        self.calls += 1
        hist = [(i%2,self.guess(view,a)) for i,a in enumerate(view.bids)]
        counts = Counter(1 if x==6 else x+1 for x in view.hand)
        raw = dict(my_dice_counts=tuple(counts[i] for i in range(1,7)),
                   player_penalties=(0,0), last_guess=hist[-1][1] if hist else None,
                   total_dice_on_table=10, current_player_id_idx=view.seat,
                   is_my_turn=True, game_round_history=hist)
        mapping = {a:self.original_ids[self.guess(view,a)] for a in view.legal
                   if self.guess(view,a) in self.original_ids}
        self.restricted_actions += len(view.legal)-len(mapping)
        if not mapping:
            raise ValueError("No representable Classic action")
        # Deliberately use the Classic mask, not Original rules.
        mask = np.zeros(self.policy.model.action_space.n,dtype=np.int8)
        mask[list(mapping.values())] = 1
        obs = {"obs": self.policy.encoder.encode_observation(raw).astype(np.float32),
               "action_mask": mask}
        tensor,_ = self.policy.model.policy.obs_to_tensor(obs)
        with torch.inference_mode():
            probs = self.policy.model.policy.get_distribution(tensor).distribution.probs.cpu().numpy()[0]
        # Match M1's deterministic inference, not CFR mixed-strategy sampling.
        return {a: float(probs[i]) for a, i in mapping.items()}

    def distribution(self, view):
        probs = self.probabilities(view)
        return {max(probs, key=probs.get): 1.0}


class CFRTable:
    """Sample the actual average policy for the exact OpenSpiel infoset."""
    def __init__(self, table):
        self.table = table

    def distribution(self, view):
        if view.info_key not in self.table:
            raise ValueError("CFR table is missing an information set")
        return {int(a):float(p) for a,p in self.table[view.info_key]}
