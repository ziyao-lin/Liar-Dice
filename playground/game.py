"""One local two-player round and a faithful decision replay."""
import secrets
from env import Challenge, Guess, LiarDiceEnv
from agents.basic_agent import ProbabilisticBasicAgent
from utils import get_legal_actions


def describe(action):
    if isinstance(action, Challenge):
        return {"type": "challenge"}
    return {"type": "bid", "mode": "wild" if action.mode == "飞" else "exact",
            "count": int(action.count), "face": int(action.face)}


def independent_probability(observation, guess):
    if not isinstance(guess, Guess):
        return None
    # Conditional on this hand only; no inference from public bidding behavior.
    rule = ProbabilisticBasicAgent("analysis", 2)
    return rule._prob_true(guess.mode, guess.count, guess.face, observation)


class Game:
    def __init__(self, mode, learned=None, *, seed=None, human_seat=0, max_turns=200, rule_params=None):
        if mode not in ("learned", "probabilistic", "tuned") or (mode == "learned" and learned is None) or (mode == "tuned" and rule_params is None):
            raise ValueError("Opponent unavailable")
        self.human = f"player_{human_seat}"
        self.agent = f"player_{1-human_seat}"
        self.mode = mode
        self.policy = learned if mode == "learned" else ProbabilisticBasicAgent(
            self.agent, 2, **(rule_params if mode == "tuned" else {}))
        self.max_turns = max_turns
        self.seed = secrets.randbits(32) if seed is None else seed
        self.env = LiarDiceEnv(num_players=2)
        self.env.reset(seed=self.seed)
        self.trace = []
        self.advance()

    @property
    def done(self):
        return all(self.env.terminations.values()) or len(self.trace) >= self.max_turns

    def _apply(self, action, distribution=None, rule_trace=None):
        seat = self.env.agent_selection
        obs = self.env.observe(seat)
        if action not in get_legal_actions(obs, 2):
            raise ValueError("Illegal action")
        row = {"player": "you" if seat == self.human else "agent", "action": describe(action),
               "hand": self.env.player_hands[seat].tolist(),
               "previous_bid_truth": independent_probability(obs, obs["last_guess"]),
               "chosen_bid_truth": independent_probability(obs, action)}
        if distribution is not None:
            row["policy_top"] = [{"action": describe(a), "probability": p} for a, p in distribution[:3]]
        if rule_trace is not None:
            row["rule_trace"] = rule_trace
        self.env.step(action)
        self.trace.append(row)

    def advance(self):
        if not self.done and self.env.agent_selection == self.agent:
            obs = self.env.observe(self.agent)
            if self.mode == "learned":
                dist = self.policy.distribution(obs)
                self._apply(dist[0][0], dist)
            else:
                chosen = self.policy.get_action(obs)
                last = obs["last_guess"]
                candidates = self.policy._propose_candidates(last, obs) if last else ()
                scored = sorted(((a, independent_probability(obs,a)) for a in candidates), key=lambda x:-x[1])
                self._apply(chosen, rule_trace={
                    "challenge_threshold": self.policy.theta_challenge,
                    "raise_target": self.policy.target_raise,
                    "candidate_truth": [{"action": describe(a), "probability": p} for a,p in scored[:3]],
                    "opening": last is None,
                })

    def move(self, data):
        if self.done or self.env.agent_selection != self.human:
            raise ValueError("Round is not awaiting your move")
        if data.get("type") == "challenge":
            action = Challenge()
        elif data.get("type") == "bid" and data.get("mode") in ("wild", "exact"):
            action = Guess("飞" if data["mode"] == "wild" else "斋", int(data["count"]), int(data["face"]))
        else:
            raise ValueError("Invalid action")
        self._apply(action)
        self.advance()
        return self.state()

    def state(self):
        ended = all(self.env.terminations.values())
        last = self.env.last_guess
        state = {"mode": self.mode, "done": self.done, "turns": len(self.trace),
                 "hand": self.env.player_hands[self.human].tolist(),
                 "last_bid": describe(last) if last else None,
                 "start": self.trace[0]["player"] if self.trace else "you",
                 "history": [{"player": row["player"], "action": row["action"]} for row in self.trace],
                 "legal": [] if self.done else [describe(a) for a in get_legal_actions(self.env.observe(self.human), 2)],
                 "your_bid_truth": independent_probability(self.env.observe(self.human), last)}
        if self.done:
            state.update(agent_hand=self.env.player_hands[self.agent].tolist(), replay=self.trace,
                         seed=self.seed, outcome=("win" if self.env.rewards[self.human] > 0 else "loss")
                         if ended else "unfinished",
                         actual_count=int(self.env._count_dice(last)) if last else None)
        return state
