"""Baseline golfer forecast: skill from past round scores only, then simulated tournaments.

    python skill.py            -> tunes on 2021-23, grades 2024-26, prints the report card

Skill is strokes better than the field per round, adjusted for how strong each field was,
with recent rounds counting more and thin histories pulled toward a below-average newcomer.
Every forecast uses only rounds played before that tournament started.
"""
import itertools, sys
import numpy as np, pandas as pd

MAJOR_CUTS = {"Masters Tournament": 50, "U.S. Open": 60, "PGA Championship": 70, "The Open": 70}


def load(path="rounds.csv.gz", min_field=30):
    d = pd.read_csv(path, dtype={"holes": str, "pars": str})
    d = d[d.strokes.between(55, 95)].copy()  # drops points-format events and unfinished rounds
    d["start"] = pd.to_datetime(d.start)
    n = d[d["round"] == 1].groupby("event_id").player_id.nunique()
    return d[d.event_id.isin(n[n >= min_field].index)].sort_values(["start", "event_id", "round"])


def walk(d, half_life=365.0, k=30.0, prior=-1.0, state=None):
    """Returns one row per golfer per event: skill before the event, and what happened."""
    w, wx, last, out = {}, {}, {}, []
    for (start, eid), e in d.groupby(["start", "event_id"], sort=True):
        def skill(p):
            if p not in w:
                return prior, 0.0
            f = .5 ** ((start - last[p]).days / half_life)
            return (wx[p] * f + k * prior) / (w[p] * f + k), w[p] * f
        pre = {p: skill(p) for p in e.player_id.unique()}
        gained = {}
        for _, r in e.groupby("round"):
            base = r.strokes.mean() + np.mean([pre[p][0] for p in r.player_id])  # field average, adjusted for field strength
            for p, s in zip(r.player_id, r.strokes):
                gained.setdefault(p, []).append(base - s)
        r1 = set(e[e["round"] == 1].player_id)
        r3 = set(e[e["round"] == 3].player_id)
        tot = e.groupby("player_id").strokes.agg(["sum", "size"])
        done = tot[tot["size"] == 4]["sum"].rank(method="min")
        order = e.groupby("player_id").finish_order.first()
        for p in r1:
            g = gained[p]
            out.append((start, eid, e.event.iat[0], e.season.iat[0], p, pre[p][0], pre[p][1], len(g), float(np.mean(g)), float(np.var(g)) if len(g) > 1 else np.nan,
                        p in r3, done.get(p, np.nan), order.get(p) == 1, len(r1), len(r3)))
        for p, g in gained.items():  # learn from this event only after forecasting it
            f = .5 ** ((start - last[p]).days / half_life) if p in w else 0.0
            w[p], wx[p], last[p] = w.get(p, 0) * f + len(g), wx.get(p, 0) * f + sum(g), start
    if state is not None:
        state.update(w=w, wx=wx, last=last)
    return pd.DataFrame(out, columns=["start", "event_id", "event", "season", "player_id", "skill", "weight", "rounds", "gained", "var",
                                      "made_cut", "pos", "won", "field", "cut_n"])


def spread(t):
    """Round-to-round noise, and the extra week-long 'form' swing, in strokes per round."""
    t = t.assign(rel=t.skill - t.groupby("event_id").skill.transform("mean"), act=t.gained - t.groupby("event_id").gained.transform("mean"))
    t = t[t.rounds >= 2]
    within = np.nanmean(t["var"] * t.rounds / (t.rounds - 1))
    form = max(np.var(t.act - t.rel) - np.mean(within / t.rounds), 0.0)
    return float(np.sqrt(within)), float(np.sqrt(form))


def simulate(skill, cut, sd_round, sd_form, n=4000, seed=0):
    """skill: array for the field. cut: how many play the weekend (None = no cut). Returns win, top-10, make-cut chances."""
    rng = np.random.default_rng(seed)
    m = len(skill)
    s = -(np.asarray(skill)[None, :, None] + rng.normal(0, sd_form, (n, m, 1))) + rng.normal(0, sd_round, (n, m, 4))  # strokes vs field
    two = s[:, :, :2].sum(2)
    made = np.ones((n, m), bool) if cut is None or cut >= m else two <= np.sort(two, 1)[:, cut - 1][:, None]
    total = np.where(made, s.sum(2), np.inf)
    rank = total.argsort(1).argsort(1)
    return (rank == 0).mean(0), ((rank < 10) & made).mean(0), made.mean(0)


def grade(t, sd_round, sd_form, usual_cut, stretch=1.0, n=4000):
    """Adds forecast chances to each row of t (one tournament at a time)."""
    parts = []
    for eid, e in t.groupby("event_id", sort=False):
        cut = MAJOR_CUTS.get(e.event.iat[0], usual_cut)
        no_cut = e.cut_n.iat[0] >= .95 * e.field.iat[0] or cut >= len(e)  # small fields use other cut rules: not graded on the cut
        win, top, made = simulate(stretch * e.skill.values, None if no_cut else cut, sd_round, sd_form, n, seed=int(eid) % 2**31)
        parts.append(e.assign(p_win=win, p_top10=top, p_cut=made, no_cut=no_cut))
    return pd.concat(parts)


def card(g):
    """Brier score (lower is better) of each forecast against an everyone-is-equal forecast."""
    rows = []
    for name, p, y, sub in (("Win", "p_win", g.won, g), ("Top 10", "p_top10", g.pos <= 10, g), ("Make cut", "p_cut", g.made_cut, g[~g.no_cut])):
        y = y.loc[sub.index].astype(float)
        base = y.groupby(sub.event_id).transform("mean")  # equal chance for everyone in that field
        rows.append((name, len(sub), np.mean((sub[p] - y) ** 2), np.mean((base - y) ** 2)))
    c = pd.DataFrame(rows, columns=["forecast", "n", "model", "equal_chance"])
    c["improvement"] = 1 - c.model / c.equal_chance
    return c


def calibration(g, p, y, bins):
    b = pd.cut(g[p], bins)
    return pd.DataFrame({"said": g.groupby(b, observed=True)[p].mean(), "happened": y.groupby(b, observed=True).mean(), "n": y.groupby(b, observed=True).size()})


def ratings(d, asof, half_life=365, k=3, prior=-.25):
    """Each golfer's skill as of a date, from every round in d: {player_id: (skill, rounds of evidence)}."""
    st = {}
    walk(d, half_life, k, prior, st)
    f = {p: .5 ** ((asof - st["last"][p]).days / half_life) for p in st["w"]}
    return {p: ((st["wx"][p] * f[p] + k * prior) / (st["w"][p] * f[p] + k), st["w"][p] * f[p]) for p in f}


def fit(d, half_life=365, k=3, prior=-.25, train=(2021, 2023)):
    """Walks the whole history with the settings tune() chose on 2021-23 and measures the spreads on those seasons."""
    t = walk(d, half_life, k, prior)
    tr = t[t.season.between(*train)]
    # shrunk skills come out too bunched together; learn how much to spread them back out
    stretch = float(np.polyfit(tr.skill - tr.groupby("event_id").skill.transform("mean"), tr.gained - tr.groupby("event_id").gained.transform("mean"), 1, w=np.sqrt(tr.rounds))[0])
    sd_round, sd_form = spread(tr.assign(skill=stretch * tr.skill))
    cuts = t[(t.season <= train[1]) & (t.cut_n < .95 * t.field) & ~t.event.isin(MAJOR_CUTS)].groupby("event_id").cut_n.first()
    return dict(t=t, stretch=stretch, sd_round=sd_round, sd_form=sd_form, usual=int(cuts.median()))


def main():
    d = load()
    best = None
    for h, k, pr in itertools.product((365, 730), (3, 6, 10), (0.0, -.25, -.5)):
        t = walk(d, h, k, pr)
        t = t[t.season.between(2021, 2023)]
        err = np.mean(((t.skill - t.groupby("event_id").skill.transform("mean")) - (t.gained - t.groupby("event_id").gained.transform("mean"))) ** 2 * t.rounds) / t.rounds.mean()
        if best is None or err < best[0]:
            best = (err, h, k, pr)
    _, h, k, pr = best
    print(f"Chosen on 2021-23: half-life {h} days, shrink {k} rounds, newcomer {pr:+.1f} strokes/round")
    m = fit(d, h, k, pr)
    t, sd_round, sd_form, stretch, usual = m["t"], m["sd_round"], m["sd_form"], m["stretch"], m["usual"]
    print(f"Stretch {stretch:.2f}; round noise {sd_round:.2f}, week-long form {sd_form:.2f} strokes; usual cut {usual} golfers")
    test = t[t.season >= 2024]
    rel, act = test.skill - test.groupby("event_id").skill.transform("mean"), test.gained - test.groupby("event_id").gained.transform("mean")
    print(f"Held-out 2024-26: {test.event_id.nunique()} events, skill vs result correlation {np.corrcoef(rel, act)[0, 1]:.3f}, slope {np.polyfit(rel, act, 1)[0]:.2f}")
    g = grade(test, sd_round, sd_form, usual, stretch)
    print(card(g).round(4).to_string(index=False))
    print("Make cut:\n", calibration(g[~g.no_cut], "p_cut", g[~g.no_cut].made_cut.astype(float), [0, .2, .35, .5, .65, .8, 1]).round(3).to_string())
    print("Top 10:\n", calibration(g, "p_top10", (g.pos <= 10).astype(float), [0, .02, .05, .1, .2, .35, 1]).round(3).to_string())
    print("Win:\n", calibration(g, "p_win", g.won.astype(float), [0, .005, .02, .05, .1, 1]).round(4).to_string())
    m = g[g.event == "Masters Tournament"]
    print("Masters only:\n", card(m).round(4).to_string(index=False))
    return g


if __name__ == "__main__":
    main()
