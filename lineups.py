"""Golf lineups for DraftKings Classic: six golfers, $50,000.

    python lineups.py DKSalaries.csv "Sony Open in Hawaii" [count] [safe|balanced|bold|scenario]

Writes projections.csv and lineups.csv (ready for DraftKings upload) next to the salary file.
"""
import math, re, sys, unicodedata
import numpy as np, pandas as pd
import dk, skill

STYLES = {"safe": 400, "balanced": 60, "bold": 15, "scenario": 1}  # simulated tournaments averaged per lineup; fewer = bolder


def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s))


def short(name):
    """First initial + last name, for "Benjamin James" vs "Ben James" or "Seung-Yul Noh" vs "S.Y. Noh"."""
    w = [norm(x) for x in re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(name), flags=re.I).split()]
    w = [x for x in w if x]
    return w[0][0] + w[-1] if len(w) > 1 else ""


def event_facts(sc, name, usual_cut):
    """Par, typical scoring and cut rule from the event's own past years (tour averages when it is new)."""
    past = sc[sc.event.map(norm) == norm(name)]
    known = len(past) > 0
    src = past if known else sc
    played = past.groupby("event_id").apply(lambda e: e[e["round"] == 3].player_id.nunique() / e[e["round"] == 1].player_id.nunique(), include_groups=False) if known else []
    no_cut = known and float(np.median(played)) >= .95
    return dict(known=known, par=int(src.par.mode()[0]), field_avg=float(src.to_par.mean()), cut=None if no_cut else skill.MAJOR_CUTS.get(name, usual_cut))


def prepare(d, asof=None):
    """Everything learned from the history up to a date; reused for every projection."""
    asof = pd.Timestamp(asof) if asof is not None else pd.Timestamp.now().normalize()
    d = d[d.start < asof]
    sc = dk.scored(d)
    names = d[d.start > asof - pd.Timedelta(days=730)].groupby("player_id").player.first()  # recent golfers only, so initials rarely clash
    initials = names.map(short)
    ev = skill.load(min_field=0)  # small invitationals (Hero, Sentry) still tell us their par, scoring and no-cut format
    return dict(m=skill.fit(d), rate=skill.ratings(d, asof), by_name={norm(v): k for k, v in d.groupby("player_id").player.first().items()},
                by_short={k: v for k, v in zip(initials, names.index) if k and (initials == k).sum() == 1},
                sc=dk.scored(ev[ev.start < asof]), tab=dk.table(sc), asof=asof, latest=d.start.max())


def parse_odds(text):
    """Pasted win odds, one golfer per line ("Scottie Scheffler +350", "Rory McIlroy 9/1" or "Xander Schauffele 12.0") -> {normalised name: chance}."""
    out = {}
    for line in str(text).splitlines():
        g = re.match(r"\s*(.*?[A-Za-z.)])[\s,;:|]*([+-]?\d+(?:\.\d+)?)(?:/(\d+))?\s*$", line)
        if not g:
            continue
        o = float(g.group(2))
        if g.group(3):
            p = float(g.group(3)) / (o + float(g.group(3)))  # fractional 9/1
        elif g.group(2)[0] in "+-" or (o >= 100 and "." not in g.group(2)):
            p = 100 / (o + 100) if o > 0 else -o / (100 - o)  # American +900 / -120
        else:
            p = 1 / o if o > 1 else None  # decimal 10.0
        if p and 0 < p < 1:
            out[norm(g.group(1))] = p
    return out


def market_skill(p, base, sd_round, sd_form, n=20000, seed=1):
    """Skills (strokes per round) that make simulated win chances match the market's. p: chance per golfer, NaN where no odds
    (those golfers keep their base skill). Win odds order and spread the listed golfers but barely say how the group compares
    with unlisted longshots, so the listed group keeps its base average."""
    p, sk, base = np.asarray(p, float), np.array(base, float), np.asarray(base, float)
    has = ~np.isnan(p)
    if p[has].sum() > 1:
        p = p / p[has].sum()  # remove the bookmaker's margin
    noise = np.random.default_rng(seed).normal(0, math.sqrt(4 * sd_round**2 + 16 * sd_form**2), (n, len(p)))
    for _ in range(60):
        sim = np.bincount((noise - 4 * sk).argmin(1), minlength=len(p)) / n
        sk[has] += .25 * np.clip(np.log((p[has] + 1 / n) / (sim[has] + 1 / n)), -2, 2)
    sk[has] += base[has].mean() - sk[has].mean()
    return sk


def project(sal, event, prep, n=10000, seed=1, cut="auto", odds=None, weight=.7):
    """sal: DraftKings salary file as a DataFrame. cut: "auto" (from the event's history), a number, or None for no cut.
    odds: {normalised name: win chance} from parse_odds; weight: how much the odds count against the results-based rating.
    Returns (table of golfers, points [sims x golfers], made cut, position, event facts)."""
    m, rate = prep["m"], prep["rate"]
    facts = event_facts(prep["sc"], event, m["usual"])
    if cut != "auto":
        facts["cut"] = cut
    t = sal.rename(columns={"Name": "name", "ID": "id", "Salary": "salary"})[["name", "id", "salary"]].reset_index(drop=True)
    t["tag"] = sal["Name + ID"].values if "Name + ID" in sal else t.name + " (" + t.id.astype(str) + ")"
    t["player_id"] = t.name.map(lambda x: prep["by_name"].get(norm(x), prep["by_short"].get(short(x))))
    t["skill"] = [rate[p][0] if p in rate else -.25 for p in t.player_id]  # unknown golfers are rated as newcomers
    t["rounds"] = [rate[p][1] if p in rate else 0.0 for p in t.player_id]
    eff = m["stretch"] * t.skill.values
    t["p_odds"] = t.name.map(lambda x: (odds or {}).get(norm(x), np.nan))
    if t.p_odds.notna().any():
        # shortcut: fixed weight on the odds, learn it once a few months of saved odds exist
        eff = weight * market_skill(t.p_odds.values, eff, m["sd_round"], m["sd_form"]) + (1 - weight) * eff
    pts, made, pos = dk.simulate(eff, facts["cut"], m["sd_round"], m["sd_form"], prep["tab"], facts["par"], facts["field_avg"], n, seed)
    t["proj"], t["ceiling"] = pts.mean(0), np.quantile(pts, .9, 0)
    t["p_cut"], t["p_top10"], t["p_win"] = made.mean(0), ((pos <= 10) & made).mean(0), ((pos == 1) & made).mean(0)
    t["value"] = t.proj / t.salary * 1000
    return t, pts, made, pos, facts


def build(t, pts, made, count=10, boldness=60, max_share=.5, min_salary=0, cap=50000, seed=1):
    """Each lineup is the best six for a random handful of simulated tournaments. Returns [(indices, scores, all-six-made-the-cut)]."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    rng, n = np.random.default_rng(seed), len(t)
    A = LinearConstraint(np.vstack([t.salary.values.astype(float), np.ones(n)]), [min_salary, 6], [cap, 6])
    used, found, limit = np.zeros(n), {}, max(1, math.ceil(max_share * count))
    for _ in range(count * 6):
        if len(found) >= count:
            break
        obj = pts[rng.integers(0, len(pts), boldness)].mean(0)
        r = milp(-obj, integrality=np.ones(n), bounds=Bounds(0, (used < limit).astype(float)), constraints=A, options={"time_limit": 5})
        if r.x is None:
            break
        pick = tuple(np.flatnonzero(r.x > .5))
        if len(pick) == 6 and pick not in found:
            found[pick] = (pts[:, pick].sum(1), made[:, pick].all(1))
            used[list(pick)] += 1
    return sorted(((p, s, c) for p, (s, c) in found.items()), key=lambda x: -x[1].mean())


def summary(t, L, pos, made):
    rows = []
    for pick, score, six in L:
        g = t.iloc[list(pick)].sort_values("salary", ascending=False)
        win = ((pos[:, pick] == 1) & made[:, pick]).any(1).mean()
        rows.append({"Salary": int(g.salary.sum()), "Average": score.mean(), "Ceiling": np.quantile(score, .9), "All six make cut": six.mean(), "Has the winner": win,
                     **{f"G{i + 1}": x for i, x in enumerate(g.name)}})
    return pd.DataFrame(rows)


def main(path, event, count=10, style="balanced"):
    sal = pd.read_csv(path, encoding="utf-8-sig")
    t, pts, made, pos, facts = project(sal, event, prepare(skill.load()))
    print(f"{event}: par {facts['par']}, typical round {facts['field_avg']:+.1f} to par, cut {facts['cut'] or 'none'}" + ("" if facts["known"] else "  (no past years found: tour averages used)"))
    miss = t[t.player_id.isna()]
    if len(miss):
        print(f"{len(miss)} golfers not found in the history, rated as newcomers:", ", ".join(miss.name.head(15)))
    t.sort_values("proj", ascending=False).drop(columns=["tag", "player_id"]).round(3).to_csv("projections.csv", index=False)
    L = build(t, pts, made, int(count), STYLES[style])
    out = summary(t, L, pos, made)
    print(out.round(2).to_string(index=False))
    pd.DataFrame([[t.tag.iat[i] for i in pick] for pick, _, _ in L], columns=["G"] * 6).to_csv("lineups.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
