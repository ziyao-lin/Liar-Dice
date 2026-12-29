import unittest
import numpy as np

from env import Challenge, Guess, LiarDiceEnv, env
from agents.basic_agent import BasicRuleAgent, ProbabilisticBasicAgent
from agents.heuristic_agent import HeuristicRuleAgent
from offline_eval import evaluate, play_round
from utils import get_legal_actions
from rl_specialized.action_spaces.player_specific import PlayerSpecificActionSpace


class EnvironmentTests(unittest.TestCase):
    def test_seed_isolation(self):
        e, other = LiarDiceEnv(2), LiarDiceEnv(2)
        e.reset(seed=42)
        first = (e.agent_selection, e.observe("player_0"))
        other.reset(seed=7)
        e.reset(seed=42)
        self.assertEqual(first, (e.agent_selection, e.observe("player_0")))
        e.reset()
        next_deal = e.observe("player_0")
        e.reset(seed=42)
        e.reset()
        self.assertEqual(next_deal, e.observe("player_0"))

    def test_private_observation_and_history(self):
        e = LiarDiceEnv(2, history_len=1)
        e.reset(seed=42)
        p = e.agent_selection
        other = next(x for x in e.agents if x != p)
        before = e.observe(p)
        e.player_hands[other] = np.ones(5, dtype=int)
        self.assertEqual(before, e.observe(p))
        e.step(Guess("飞", 3, 2))
        e.step(Guess("飞", 3, 3))
        self.assertEqual(len(e.observe(p)["game_round_history"]), 1)
        self.assertEqual(len(e.round_history), 2)

    def test_masks_and_snapshot(self):
        for n in (2, 3, 4):
            e = LiarDiceEnv(n)
            e.reset(seed=42)
            for _ in range(10):
                obs = e.observe(e.agent_selection)
                legal = get_legal_actions(obs, n)
                mask = e.get_action_mask(obs)
                self.assertEqual(set(legal), {e.action_to_object(int(i)) for i in np.flatnonzero(mask)})
                bids = [a for a in legal if isinstance(a, Guess)]
                if not bids:
                    break
                e.step(bids[-1])
                self.assertTrue(np.array_equal(mask, e.get_action_mask(obs)))
            specialized = LiarDiceEnv(n, use_specialized_action_space=True)
            specialized.reset(seed=3)
            sp = PlayerSpecificActionSpace(n)
            for _ in range(8):
                obs = specialized.observe(specialized.agent_selection)
                mask = specialized.get_action_mask(obs)
                self.assertTrue(np.array_equal(mask, sp.get_action_mask(obs)))
                for i in range(sp.get_action_space_size()):
                    self.assertEqual(sp.action_to_id(specialized.action_to_object(i)), i)
                ids = [int(i) for i in np.flatnonzero(mask) if i]
                if not ids:
                    break
                specialized.step(specialized.action_to_object(ids[-1]))

    def test_terminal_rewards_and_dead_steps(self):
        e = env(num_players=2)
        e.reset(seed=42)
        p = e.agent_selection
        other = next(x for x in e.agents if x != p)
        e.unwrapped.player_hands[p] = np.array([1, 1, 2, 3, 4])
        e.unwrapped.player_hands[other] = np.array([2, 2, 3, 4, 5])
        e.step(Guess("飞", 5, 2))
        self.assertEqual(e.last()[1], 0)
        e.step(Challenge())  # two ones + three twos -> true
        terminal = {}
        for player in e.agent_iter():
            _, reward, done, truncated, _ = e.last()
            self.assertTrue(done)
            self.assertFalse(truncated)
            terminal[player] = reward
            e.step(None)
        self.assertEqual(terminal, {p: 1, other: -1})
        self.assertEqual(e.agents, [])

    def test_invalid_bids(self):
        for action in [Guess("飞", 3, 1), Guess("斋", 11, 2), Guess("斋", 3, 0), Challenge()]:
            e = LiarDiceEnv(2)
            e.reset(seed=0)
            p = e.agent_selection
            e.step(action)
            self.assertEqual(e.rewards[p], -1)
            self.assertTrue(all(e.terminations.values()))

    def test_baseline_edge_cases(self):
        e = LiarDiceEnv(2)
        e.reset(seed=0)
        p = e.agent_selection
        e.player_hands[p] = np.ones(5, dtype=int)
        obs = e.observe(p)
        self.assertIn(HeuristicRuleAgent(p, 2).get_action(obs), get_legal_actions(obs, 2))
        obs["last_guess"] = Guess("斋", 3, 6)
        self.assertEqual(BasicRuleAgent(p, 2).get_action(obs), Guess("斋", 3, 1))
        for action in ProbabilisticBasicAgent(p, 2)._propose_candidates(Guess("斋", 6, 2), obs):
            self.assertLessEqual(action.count, 10)

    def test_bounded_evaluation_and_repeatability(self):
        a = evaluate("random", "probabilistic", 20, 42)
        self.assertEqual(a, evaluate("random", "probabilistic", 20, 42))
        self.assertEqual(a["wins"] + a["losses"] + a["unfinished"], 20)
        self.assertEqual(a["illegal_actions"], 0)
        capped = evaluate("random", "random", 20, 42, max_turns=1)
        self.assertEqual((capped["wins"], capped["losses"], capped["unfinished"]), (0, 0, 20))


if __name__ == "__main__":
    unittest.main()
