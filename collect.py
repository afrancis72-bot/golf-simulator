"""Collect PGA Tour round and hole scores from ESPN's public scoreboard feed.

    python collect.py 2019 2026      -> rounds.csv.gz (one row per golfer per round)

The feed is unofficial and undocumented. Rounds 1-4 only (playoff holes are dropped).
"""
import csv, gzip, json, sys, time, urllib.request

URL = "https://site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard?dates="
COLS = ["season", "event_id", "event", "start", "player_id", "player", "finish_order", "to_par", "round", "strokes", "holes", "pars"]


def get(dates):
    for wait in (0, 5, 20):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(URL + dates, headers={"User-Agent": "python-data-collector"}), timeout=60) as r:
                return json.load(r)
        except Exception as e:  # network hiccup: retry twice, then give up on this request
            err = e
    raise err


def rel(text):  # "E", "-1", "+2" -> strokes relative to par on that hole
    try:
        return 0 if text in ("E", None, "") else int(text)
    except ValueError:  # the feed sometimes says "OTHER"
        return None


def rounds(season, e):
    """One row per golfer per completed round of event `e`."""
    for c in e["competitions"][0].get("competitors", []):
        who = c.get("athlete") or {}
        if not (c.get("id") or who.get("id")) or not who.get("displayName"):
            continue  # team events list pairs, not golfers: skipped
        for r in c.get("linescores", []):
            if not 1 <= r.get("period", 0) <= 4 or not r.get("value"):
                continue
            h = sorted(r.get("linescores", []), key=lambda x: x["period"])
            ok = len(h) == 18 and all(1 <= x.get("value", 0) <= 15 for x in h)
            holes = "".join(format(int(x["value"]), "x") for x in h) if ok else ""
            d = [rel(x.get("scoreType", {}).get("displayValue")) for x in h]
            pars = "".join(str(int(x["value"]) - k) for x, k in zip(h, d)) if ok and None not in d else ""
            if ok and sum(int(x, 16) for x in holes) != int(r["value"]):
                holes = pars = ""  # hole scores that don't add up to the round are not trusted
            yield [season, e["id"], e["name"], e["date"][:10], c.get("id") or who["id"], who["displayName"], c.get("order"), c.get("score"),
                   r["period"], int(r["value"]), holes, pars]


def main(first, last, path="rounds.csv.gz"):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for season in range(first, last + 1):
            cal = get(str(season))["leagues"][0]["calendar"]
            n = 0
            for ev in cal:
                day = ev["startDate"][:10].replace("-", "")
                found = [e for e in get(day)["events"] if e.get("id") == ev["id"] and e.get("competitions")]
                rows = list(rounds(season, found[0])) if found else []
                w.writerows(rows)
                n += len(rows)
                if not rows:
                    print("  no rounds:", season, ev["label"], flush=True)
                time.sleep(1)  # be gentle with a free feed
            print(season, len(cal), "events", n, "rounds", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
