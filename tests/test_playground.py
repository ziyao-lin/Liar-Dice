import unittest
from playground.game import Game


class GameTests(unittest.TestCase):
    def test_rounds_hide_private_information_and_reveal_at_end(self):
        for seed in range(20):
            game = Game("probabilistic", seed=seed, human_seat=seed % 2)
            while not game.done:
                state = game.state()
                self.assertNotIn("agent_hand", state)
                self.assertNotIn("replay", state)
                self.assertNotIn("seed", state)
                self.assertTrue(all(set(row) == {"player", "action"} for row in state["history"]))
                game.move(state["legal"][0])
            state = game.state()
            self.assertEqual(len(state["agent_hand"]), 5)
            self.assertEqual(len(state["replay"]), state["turns"])
            self.assertIn(state["outcome"], ["win", "loss", "unfinished"])
            self.assertEqual(state["legal"], [])

    def test_illegal_bid_rejected_without_mutating_state(self):
        game = Game("probabilistic", seed=123)
        before = game.state()
        with self.assertRaises(ValueError):
            game.move({"type": "bid", "mode": "wild", "count": 99, "face": 4})
        self.assertEqual(before, game.state())

    def test_action_cap_is_unfinished(self):
        for seed in range(20):
            game = Game("probabilistic", seed=seed, max_turns=1)
            if not game.done:
                game.move(game.state()["legal"][0])
            self.assertEqual(game.state()["outcome"], "unfinished")


if __name__ == "__main__":
    unittest.main()
