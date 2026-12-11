"""DraftKings Classic golf points: scored from real hole-by-hole rounds, and simulated per golfer.

    python dk.py     -> grades projected DraftKings points on 2024-26

A simulated round gets the DraftKings points of a real past round with the same score to par,
so birdie streaks and bogey-free bonuses come from what golfers actually did.
"""
import numpy as np, pandas as pd
import skill

HOLE = {-3: 13, -2: 8, -1: 3, 0: .5, 1: -.5}  # double bogey or worse: -1
FINISH = [(1, 30), (2, 20), (3, 18), (4, 16), (5, 14), (6, 12), (7, 10), (8, 9), (9, 8), (10, 7), (15, 6), (20, 5), (25, 4), (30, 3), (40, 2), (50, 1)]
PLACE = np.zeros(400)
for top, pts in reversed(FINISH):
    PLACE[1:top + 1] = pts  # PLACE[position] = finishing points; tied golfers all get their tied position's points


def round_points(holes, pars):
    """One round's points: per-hole scoring, hole in one, a streak of three birdies or better, a bogey-free round."""
    d = [int(h, 16) - int(p) for h, p in zip(holes, pars)]
    pts = sum(HOLE.get(max(x, -3), -1) for x in d) + 5 * sum(h == "1" for h in holes)
    streak = any(d[i] < 0 and d[i + 1] < 0 and d[i + 2] < 0 for i in range(16))
    return pts + 3 * streak + 3 * (max(d) <= 0)


def scored(d):
    """Adds to_par and DraftKings round points to every round that has trusted hole scores."""
    d = d[d.holes.notna() & d.pars.fillna("").str.fullmatch("[345]{18}")].copy()  # the feed's par labels are sometimes garbled
    d["par"] = d.pars.map(lambda p: sum(map(int, p)))
    d["to_par"] = d.strokes - d.par
    d["pts"] = [round_points(h, p) for h, p in zip(d.holes, d.pars)]
    return d


def actual(e):
    """Real DraftKings points per golfer for one event (rows from scored()); golfers missing a round's holes are left out."""
    n = e.groupby("player_id").strokes.agg(["sum", "size", "max"])
    pts = e.groupby("player_id").pts.sum()
    done = n[n["size"] == 4]
    pos = done["sum"].rank(method="min").astype(int)
    won = e.groupby("player_id").finish_order.first() == 1
    pos[(pos == 1) & ~won.reindex(pos.index).fillna(False)] = 2  # lost a playoff
    return pts.add(pd.Series(PLACE[pos.clip(upper=399)], pos.index), fill_value=0).add(5.0 * (done["max"] < 70), fill_value=0)


def table(d):
    """to_par -> array of real DraftKings round points at that score (thin tails borrow from the nearest score with 30+ rounds)."""
    g = {k: v.values for k, v in d.groupby("to_par").pts}
    ok = sorted(k for k, v in g.items() if len(v) >= 30)
    return {k: g[min(ok, key=lambda j: abs(j - k))] for k in range(-20, 31)}


def simulate(skills, cut, sd_round, sd_form, tab, par=71, field_avg=-.5, n=4000, seed=0):
    """Returns (points [n sims x golfers], made_cut, position). skills are strokes better than the field per round."""
    rng = np.random.default_rng(seed)
    m = len(skills)
    rel = np.asarray(skills, float) - np.mean(skills)  # field_avg is this field's average, so only skill relative to it matters
    s = field_avg - (rel[None, :, None] + rng.normal(0, sd_form, (n, m, 1))) + rng.normal(0, sd_round, (n, m, 4))
    s = np.clip(np.rint(s), -20, 30).astype(int)  # score to par, each round
    two = s[:, :, :2].sum(2)
    made = np.ones((n, m), bool) if cut is None or cut >= m else two <= np.sort(two, 1)[:, cut - 1][:, None]  # ties at the line play on
    rp = np.zeros((n, m, 4))
    for v in np.unique(s):
        at = s == v
        rp[at] = rng.choice(tab[v], at.sum())
    pts = rp[:, :, :2].sum(2) + np.where(made, rp[:, :, 2:].sum(2), 0)
    total = np.where(made, s.sum(2), 10**6)
    order = np.sort(total, 1)
    pos = np.stack([np.searchsorted(order[i], total[i]) + 1 for i in range(n)])  # ties share the best position
    pts += np.where(made, PLACE[np.minimum(pos, 399)], 0) + 5 * (made & ((s + par).max(2) < 70))
    return pts, made, pos


def grade(d, first=2024, n=2000):
    """Projects every 2024+ event from earlier rounds only; returns one row per golfer with projection and real points."""
    m = skill.fit(d)
    sc = scored(d)
    tab = table(sc[sc.season < first])
    hist = sc.groupby(["event", "season"]).to_par.mean()  # how each event has played, by year
    out = []
    for eid, e in m["t"][m["t"].season >= first].groupby("event_id", sort=False):
        ev = sc[sc.event_id == eid]
        if ev.empty:
            continue
        name, season = e.event.iat[0], e.season.iat[0]
        past = hist[name][hist[name].index < season] if name in hist.index.get_level_values(0) else []
        avg = float(np.mean(past)) if len(past) else float(sc[sc.season < first].to_par.mean())
        cut = skill.MAJOR_CUTS.get(name, m["usual"])
        no_cut = e.cut_n.iat[0] >= .95 * e.field.iat[0] or cut >= len(e)
        pts, made, _ = simulate(m["stretch"] * e.skill.values, None if no_cut else cut, m["sd_round"], m["sd_form"], tab, int(ev.par.mode()[0]), avg, n, int(eid) % 2**31)
        played = d[d.event_id == eid].groupby("player_id").size()
        full = ev.groupby("player_id").size().reindex(played.index).fillna(0) == played  # every round has hole scores
        real = actual(ev).reindex(e.player_id.values)
        out.append(e.assign(proj=pts.mean(0), p10=np.quantile(pts, .1, 0), p90=np.quantile(pts, .9, 0), sd=pts.std(0), actual=real.values,
                            complete=full.reindex(e.player_id.values).fillna(False).values, field_avg=avg))
    g = pd.concat(out)
    return g[g.complete & g.actual.notna()]


def main():
    g = grade(skill.load())
    flat = g.groupby("event_id").actual.transform("mean")
    print(f"{g.event_id.nunique()} events, {len(g)} golfer-tournaments")
    print(f"Average miss: model {np.mean(abs(g.proj - g.actual)):.1f} points, everyone-gets-the-field-average {np.mean(abs(flat - g.actual)):.1f}")
    print(f"Average projected {g.proj.mean():.1f}, actual {g.actual.mean():.1f}; correlation {np.corrcoef(g.proj, g.actual)[0, 1]:.2f}")
    print(f"Actual above the 90th-percentile ceiling: {np.mean(g.actual > g.p90):.1%} (should be 10%); below the 10th-percentile floor: {np.mean(g.actual < g.p10):.1%}")
    b = pd.qcut(g.proj, 8)
    print(g.groupby(b, observed=True).agg(projected=("proj", "mean"), actual=("actual", "mean"), ceiling=("p90", "mean"), n=("proj", "size")).round(1).to_string())
    return g


if __name__ == "__main__":
    main()
