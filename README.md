# Golf simulator

Predicts PGA Tour golfer results from past round scores, then DraftKings points, then lineups.

- `collect.py` — downloads round and hole scores (free public feed) into `rounds.csv.gz`. Rerun weekly: `python collect.py 2019 2026`
- `skill.py` — golfer skill and tournament simulation; `python skill.py` prints the report card on held-out seasons
- `dk.py` — DraftKings Classic scoring and simulated points; `python dk.py` grades projected points
- `lineups.py` — `python lineups.py DKSalaries.csv "Tournament name" 10 balanced` writes `projections.csv` and `lineups.csv`
- `app.py` — the Streamlit page: upload a DraftKings golf salary file, get projections and lineups
- `test_skill.py` — `python -m unittest test_skill`

Every forecast uses only rounds played before the tournament started.
