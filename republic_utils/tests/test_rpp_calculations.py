import unittest
import pandas as pd
import numpy as np
from republic_utils import rpp_calculations as rc


class TestRppCalculations(unittest.TestCase):
    def setUp(self):
        # presence covering 1676-12-20 .. 1678-01-10 daily
        idx = pd.period_range(start='1676-12-20', end='1678-01-10', freq='D')
        np.random.seed(0)
        # binary presence for 4 deputies
        data = (np.random.RandomState(0).rand(len(idx), 4) > 0.5).astype(int)
        self.presence = pd.DataFrame(data, index=idx, columns=['10', '20', '30', '40'])

        # events spanning before and after 1677
        events = [
            {'date': '1676-12-25', 'person_id': 'A'},
            {'date': '1676-12-25', 'person_id': 'B'},
            {'date': '1677-06-01', 'person_id': 'A'},
            {'date': '1678-01-05', 'person_id': 'C'},
        ]
        self.events_df = pd.DataFrame(events)

        # dict-style same mentions for comparison
        self.person_dates = {
            'A': ['1676-12-25', '1677-06-01'],
            'B': ['1676-12-25'],
            'C': ['1678-01-05']
        }

    def test_build_mentions_from_events_matches_dict_builder(self):
        idx = self.presence.index
        m_events = rc.build_mentions_df_from_events(self.events_df, 'date', 'person_id', idx)
        m_dict = rc.build_mentions_df(self.person_dates, idx)
        # columns may differ ordering; align
        for col in m_dict.columns:
            self.assertIn(col, m_events.columns)
            self.assertTrue((m_dict[col] == m_events[col]).all())

    def test_rpp_from_passport_global_manual_check(self):
        idx = self.presence.index
        mentions = rc.build_mentions_df_from_events(self.events_df, 'date', 'person_id', idx)
        # compute global expected RPP
        rpp = rc.rpp_from_passport(self.presence, mentions, expected_method='global', min_mentions=1, fillna_zero=False)
        # manual check for person B (single mention on 1676-12-25)
        person = 'B'
        if person in mentions.columns:
            mention_dates = mentions.index[mentions[person] > 0]
            observed = self.presence.loc[mention_dates].sum()
            n_days = len(self.presence)
            prob = self.presence.sum(axis=0) / float(n_days)
            total = mentions[person].sum()
            expected = total * prob
            # RPP vector for B (per deputy) equals (observed - expected)/expected
            expected_safe = expected.replace({0: np.nan})
            manual = (observed - expected) / expected_safe
            # compare for finite entries
            for col in manual.index:
                if pd.isna(manual[col]):
                    self.assertTrue(pd.isna(rpp.loc[person, col]))
                else:
                    self.assertAlmostEqual(rpp.loc[person, col], manual[col], places=8)

    def test_rpp_from_passport_rolling_runs(self):
        idx = self.presence.index
        mentions = rc.build_mentions_df_from_events(self.events_df, 'date', 'person_id', idx)
        rpp = rc.rpp_from_passport(self.presence, mentions, expected_method='rolling', rolling_window_days=30, min_mentions=1)
        # ensure shape and finite values
        self.assertEqual(rpp.shape[0], mentions.shape[1])
        self.assertTrue(np.isfinite(rpp.values).all())


if __name__ == '__main__':
    unittest.main()
