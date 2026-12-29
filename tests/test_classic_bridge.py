"""Optional OpenSpiel interoperability checks; skip without optional package."""
import importlib.util
import unittest

HAS_SPIEL=importlib.util.find_spec("pyspiel") is not None


@unittest.skipUnless(HAS_SPIEL,"optional OpenSpiel not installed")
class ClassicBridgeTests(unittest.TestCase):
    def test_info_state_privacy_and_truth(self):
        from playground.classic_probe import game_for
        from playground.classic import observe,belief
        # Player 0 has five ones (OpenSpiel face 1, displayed face 2);
        # change only player 1's hand.
        game=game_for(5,6)
        views=[]
        for other in (0,5):
            s=game.new_initial_state()
            for a in [0]*5+[other]*5:
                s.apply_action(a)
            v=observe(s,5,6)
            views.append(v)
            self.assertEqual(belief(v,4*6),1.)  # quantity 5, face 1
            self.assertAlmostEqual(belief(v,5),1-(5/6)**5)  # quantity 1, wild face
        self.assertEqual(views[0],views[1])

    def test_classic_one_die_cfr_policy_and_legal_moves(self):
        import numpy as np
        import pyspiel
        from playground.classic import observe,CFRTable
        from playground.classic_probe import game_for,evaluate
        from playground.classic import ClassicRule
        g=game_for(1,4)
        solver=pyspiel.CFRPlusSolver(g)
        past=pyspiel.exploitability(g,solver.tabular_average_policy())
        for _ in range(10):
            solver.evaluate_and_update_policy()
        final=pyspiel.exploitability(g,solver.tabular_average_policy())
        self.assertLess(final,past)
        p=CFRTable(solver.tabular_average_policy().policy_table())
        self.assertEqual(evaluate(1,4,p,ClassicRule(),20,97)["unfinished"],0)

    def test_original_bridge_chance_and_cap(self):
        from playground.original_mccfr_probe import OriginalGame
        from env import Guess
        for starter in (0,1):
            s=OriginalGame(cap=2).new_initial_state()
            for a in [0]*5+[5]*5+[starter]:
                s.apply_action(a)
            self.assertEqual(s.current_player(),starter)
            # Root opening can't be challenge and needs count > 2.
            self.assertNotIn(0,s.legal_actions())
            self.assertTrue(all(s.env.action_to_object(a).count>2 for a in s.legal_actions()))
            # One high bid followed by a legal non-challenge reaches the cap.
            s.apply_action(s.action_ids[Guess('飞',3,2)])
            self.assertIn(0,s.legal_actions())
            s.apply_action(next(a for a in s.legal_actions() if a!=0))
            self.assertTrue(s.is_terminal())
            self.assertEqual(s.player_return(0),0.)
            self.assertEqual(s.player_return(1),0.)

    def test_original_stock_mccfr_runs(self):
        from playground.original_mccfr_probe import OriginalGame
        from open_spiel.python.algorithms import outcome_sampling_mccfr
        import numpy as np
        np.random.seed(7)
        solver=outcome_sampling_mccfr.OutcomeSamplingSolver(OriginalGame())
        for _ in range(3):
            solver.iteration()
        self.assertGreater(len(solver._infostates),0)


if __name__=="__main__":
    unittest.main()
