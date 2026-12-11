import math
import unittest
import numpy as np, pandas as pd
import lineups, skill


def world(seed=0, players=60, events=40):
    rng = np.random.default_rng(seed)
    true = rng.normal(0, 1, players)
    rows = []
    for e in range(events):
        for r in (1, 2, 3, 4):
            for p in range(players):
                rows.append((2020 + e // 20, e, "Test Open", pd.Timestamp("2020-01-01") + pd.Timedelta(days=7 * e), p, f"P{p}", p + 1, 0, r,
                             int(round(71 - true[p] + rng.normal(0, 2.8)))))
    return true, pd.DataFrame(rows, columns=["season", "event_id", "event", "start", "player_id", "player", "finish_order", "to_par", "round", "strokes"])


class T(unittest.TestCase):
    def test_recovers_skill_and_never_looks_ahead(self):
        true, d = world()
        t = skill.walk(d)
        last = t[t.event_id == 39].set_index("player_id").skill
        self.assertGreater(np.corrcoef(last, true[last.index])[0, 1], .85)
        d2 = d.copy()
        d2.loc[d2.event_id == 39, "strokes"] += 9  # change the final event's results
        pd.testing.assert_series_equal(skill.walk(d2).skill, t.skill)  # no forecast may move

    def test_simulation_adds_up(self):
        win, top, made = skill.simulate(np.r_[2.0, np.zeros(99)], 65, 2.8, .6, n=2000)
        self.assertAlmostEqual(win.sum(), 1, places=6)
        self.assertAlmostEqual(made.sum(), 65, places=6)
        self.assertGreater(win[0], 5 * win[1:].mean())

    def test_draftkings_scoring(self):
        import dk
        # a real 66 at Augusta: 4 birdies, 1 eagle, 13 pars, no bogeys, no three-in-a-row streak
        self.assertEqual(dk.round_points("444343454333344344", "454343454443545344"), 4 * 3 + 8 + 13 * .5 + 3)
        self.assertEqual(dk.round_points("3" * 18, "4" * 18), 18 * 3 + 3 + 3)  # streak and bogey-free bonuses
        self.assertEqual((dk.PLACE[1], dk.PLACE[10], dk.PLACE[11], dk.PLACE[50], dk.PLACE[51]), (30, 7, 6, 1, 0))
        tab = {k: np.array([20.0 - 3 * k]) for k in range(-20, 31)}
        pts, made, pos = dk.simulate(np.r_[3.0, np.zeros(99)], 65, 2.8, .6, tab, n=500)
        self.assertTrue((made.sum(1) >= 65).all())  # ties at the cut line play on
        self.assertTrue((pos.min(1) == 1).all())
        self.assertGreater(pts[:, 0].mean(), pts[:, 1:].mean() + 15)
    def test_lineups_are_legal_and_names_match(self):
        import lineups
        self.assertEqual(lineups.norm("Ludvig Åberg"), lineups.norm("Ludvig Aberg"))
        self.assertEqual(lineups.norm("Davis Love III"), lineups.norm("davis love"))
        rng = np.random.default_rng(0)
        t = pd.DataFrame({"name": [f"P{i}" for i in range(40)], "salary": np.linspace(6000, 11500, 40).round(-2)})
        pts = rng.normal(40 + 4 * np.arange(40) / 4, 25, (300, 40))
        made = rng.random((300, 40)) < .6
        L = lineups.build(t, pts, made, 8, 15, max_share=.5)
        self.assertEqual(len(L), 8)
        self.assertEqual(len({p for p, _, _ in L}), 8)
        for pick, score, six in L:
            self.assertEqual(len(set(pick)), 6)
            self.assertLessEqual(t.salary.iloc[list(pick)].sum(), 50000)
        self.assertLessEqual(max(np.bincount(np.concatenate([p for p, _, _ in L]), minlength=40)), 4)  # nobody in more than half

    def test_short_names(self):
        self.assertEqual([lineups.short(x) for x in ("Benjamin James", "Ben James", "Seung-Yul Noh", "S.Y. Noh", "Jordan L. Smith", "Davis Love III")],
                         ["bjames", "bjames", "snoh", "snoh", "jsmith", "dlove"])

    def test_odds_are_read_and_matched(self):
        o = lineups.parse_odds("Scottie Scheffler +300\nRory McIlroy 9/1\nLudvig Åberg, 21.0\nnot a line\nJ.J. Spaun -150")
        self.assertEqual([round(o[k], 3) for k in ("scottiescheffler", "rorymcilroy", "ludvigaberg", "jjspaun")], [.25, .1, .048, .6])
        true = np.linspace(1.5, -1.5, 30)
        noise = np.random.default_rng(5).normal(0, math.sqrt(4 * 2.85**2 + 16 * .61**2), (200000, 30))
        p = np.bincount((noise - 4 * true).argmin(1), minlength=30) / 200000
        p[25:] = np.nan  # five golfers with no odds keep their own rating
        got = lineups.market_skill(p, np.where(np.isnan(p), true, true[:25].mean()), 2.85, .61)
        self.assertLess(np.abs(got[:12] - true[:12]).max(), .15)  # favourites are pinned down well; longshots less so


if __name__ == "__main__":
    unittest.main()
