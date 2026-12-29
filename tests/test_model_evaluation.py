"""Check the real checkpoint evaluators' treatment of unfinished games."""
import importlib.util
import unittest

from env import Guess, LiarDiceEnv


class CyclingPolicy:
    def get_action(self, observation):
        last = observation["last_guess"]
        # Legal cross-mode loop, intentionally never challenges.
        return Guess("斋", 3, 2) if last and last.mode == "飞" else Guess("飞", 6, 2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional RL dependencies not installed")
class DQNEvaluationTests(unittest.TestCase):
    def test_cap_is_not_win_or_loss(self):
        from evaluator import ModelEvaluator

        evaluator = object.__new__(ModelEvaluator)
        evaluator.env = LiarDiceEnv(2)
        evaluator.dqn_agent = CyclingPolicy()
        result = evaluator.evaluate_against_opponent("cycle", CyclingPolicy(), 1, verbose=False)
        self.assertEqual((result["dqn_wins"], result["opponent_wins"], result["unfinished"]), (0, 0, 1))
        self.assertEqual(result["winrate"], 0)


@unittest.skipUnless(importlib.util.find_spec("stable_baselines3"), "optional PPO dependencies not installed")
class PPOEvaluationTests(unittest.TestCase):
    def test_cap_is_not_win_or_loss(self):
        from rl_specialized.evaluator import SpecializedEvaluator

        evaluator = object.__new__(SpecializedEvaluator)
        evaluator.env = LiarDiceEnv(2, use_specialized_action_space=True)
        evaluator.policy_agent = CyclingPolicy()
        evaluator.verbose = False
        result = evaluator.evaluate_against_opponent("cycle", CyclingPolicy(), 1)
        self.assertEqual((result["wins"], result["losses"], result["unfinished"]), (0, 0, 1))
        self.assertEqual(result["winrate"], 0)


if __name__ == "__main__":
    unittest.main()
