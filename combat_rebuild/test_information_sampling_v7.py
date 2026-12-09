import unittest
from .test_information_selector import *
from .information_selector_v7 import InformationSelector
from .query_input_v2 import QuerySession
from .test_query_online_v3 import UnitSheetAcquisition


class QuerySampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        UnitSheetAcquisition.setUpClass()

    def test_seed_and_same_tick_budget(self):
        import torch
        source = UnitSheetAcquisition
        symbols = sorted(source.catalogue.symbols)
        blueprints = sorted(source.catalogue.data["entries"])
        torch.manual_seed(271)
        a = InformationSelector(symbols, blueprints)
        b = InformationSelector(symbols, blueprints)
        b.load_state_dict(a.state_dict())
        a.configure_sampling(seed=20261020)
        b.configure_sampling(seed=20261020)
        sessions = [QuerySession(source.catalogue), QuerySession(source.catalogue)]
        histories = []
        for model, session in zip((a, b), sessions):
            session.advance(source.frame, episode=source.game)
            history = []
            for _ in range(3):
                request, trace = model.choose(session.observation())
                history.append(request)
                if request is None:
                    break
                self.assertIn(request, session.requests())
                self.assertNotIn(request, history[:-1])
                session.answer(request)
            if session.used == 3:
                self.assertIsNone(model.choose(session.observation())[0])
            histories.append(history)
        self.assertEqual(histories[0], histories[1])


if __name__ == "__main__":
    unittest.main()
