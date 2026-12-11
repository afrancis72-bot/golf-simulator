"""Golf simulator: upload a DraftKings Classic golf salary file, get projections and lineups."""
import importlib, io, os
import numpy as np, pandas as pd, streamlit as st
import dk, lineups, skill

for _m in (skill, dk, lineups):  # the host keeps old copies of these in memory after an update; always use what is on disk
    importlib.reload(_m)

st.set_page_config(page_title="Golf simulator", layout="wide")
st.title("Golf simulator")


@st.cache_resource(show_spinner="Reading the results history…")
def history(stamp):  # stamp changes when the results file or the model code does, so a weekly update is picked up
    return lineups.prepare(skill.load())


@st.cache_data(show_spinner="Simulating the tournament…")
def run(data, event, out, cut, n, stamp, odds=(), weight=.7):
    sal = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")
    return lineups.project(sal[~sal.Name.isin(out)], event, history(STAMP), n=n, cut=cut, odds=dict(odds), weight=weight)


STAMP = max(os.path.getmtime(f) for f in ("rounds.csv.gz", "lineups.py", "skill.py", "dk.py"))
prep = history(STAMP)
events = sorted(prep["sc"][prep["sc"].season >= prep["sc"].season.max() - 2].event.unique())
with st.sidebar:
    up = st.file_uploader("DraftKings golf salary file", type="csv")
    named = pd.read_csv(io.BytesIO(up.getvalue()), encoding="utf-8-sig")["Game Info"].iat[0] if up is not None else None
    match = [e for e in events if lineups.norm(e) == lineups.norm(named)] if isinstance(named, str) else []
    event = st.selectbox("Tournament", ["(new tournament)"] + events, events.index(match[0]) + 1 if match else 0, key=f"ev{up.file_id if up else ''}", help="Sets par, how the course usually scores, and the cut rule from the event's own past years.")
    n = st.select_slider("Simulated tournaments", [2000, 5000, 10000], 5000)
    st.caption(f"Results history through {prep['latest']:%b %d, %Y}.")

if up is None:
    st.info("Upload a DraftKings Classic golf salary file in the sidebar to begin.")
    st.stop()
raw = pd.read_csv(io.BytesIO(up.getvalue()), encoding="utf-8-sig")
if not {"Name", "ID", "Salary"} <= set(raw.columns):
    st.error("That doesn't look like a DraftKings salary file. It needs Name, ID and Salary columns.")
    st.stop()
if "Roster Position" in raw and raw["Roster Position"].eq("CPT").any():
    st.error("That is a Showdown file. This page handles Classic golf slates (six golfers) only.")
    st.stop()

facts = lineups.event_facts(prep["sc"], event, prep["m"]["usual"])
with st.sidebar:
    out = st.multiselect("Golfers withdrawn", sorted(raw.Name), key=f"out{up.file_id}")
    cut = st.number_input("Golfers making the cut (0 = no cut)", 0, 200, (facts["cut"] or 0) if (facts["cut"] or 0) < len(raw) else 0, key=f"cut{up.file_id}{event}",
                          help="Filled in from this tournament's history. Change it if the format changed.")
    text = st.text_area("Win odds (optional)", height=140, placeholder="Scottie Scheffler +350\nRory McIlroy +900\n…",
                        help="Paste this week's odds to win, one golfer per line, name then odds. American (+350), fractional (7/2) and decimal (4.5) all work.")
    odds = lineups.parse_odds(text)
    weight = st.slider("Weight on the odds", 0, 100, 70, 10, format="%d%%", disabled=not odds,
                       help="How much the betting market counts against the rating from past results. Not yet tuned: there is no odds history to learn it from.") / 100
t, pts, made, pos, facts = run(up.getvalue(), event, tuple(out), int(cut) or None, n, STAMP, tuple(sorted(odds.items())), weight)

note = f"Par {facts['par']}, a typical round is {facts['field_avg']:+.1f} to par, " + (f"{facts['cut']} golfers make the cut." if facts["cut"] else "no cut.")
st.caption(note if facts["known"] else "No past years found for this tournament, so tour averages are used. " + note)
if odds:
    known = {lineups.norm(x) for x in t.name}
    st.caption(f"Odds used for {int(t.p_odds.notna().sum())} of {len(t)} golfers at {weight:.0%} weight."
               + (f" {len(set(odds) - known)} pasted names matched no golfer in the salary file." if set(odds) - known else "")
               + (" Golfers without odds keep their results-based rating." if t.p_odds.isna().any() else ""))
elif text.strip():
    st.warning("No odds could be read. Use one golfer per line, name then odds, like: Scottie Scheffler +350")
new = t[t.player_id.isna()]
if len(new):
    st.warning(f"{len(new)} golfers have no results history and are rated as newcomers: " + ", ".join(new.name.head(12)) + ("…" if len(new) > 12 else ""))

pct = lambda c: st.column_config.NumberColumn(c, format="percent")
tab_p, tab_l = st.tabs(["Projections", "Lineups"])
with tab_p:
    show = t.sort_values("proj", ascending=False).rename(columns={"name": "Golfer", "salary": "Salary", "proj": "Projection", "ceiling": "Ceiling", "value": "Points per $1,000",
                                                                 "p_cut": "Make cut", "p_top10": "Top 10", "p_win": "Win", "p_odds": "Win (odds)", "rounds": "Rounds of history"})
    st.dataframe(show[["Golfer", "Salary", "Projection", "Ceiling", "Points per $1,000", "Make cut", "Top 10", "Win"] + (["Win (odds)"] if odds else []) + ["Rounds of history"]], hide_index=True, height=600, column_config={
        "Salary": st.column_config.NumberColumn(format="$%d"), "Projection": st.column_config.NumberColumn(format="%.1f"), "Ceiling": st.column_config.NumberColumn(format="%.0f", help="Beaten one time in ten."),
        "Points per $1,000": st.column_config.NumberColumn(format="%.2f"), "Make cut": pct("Make cut"), "Top 10": pct("Top 10"), "Win": pct("Win"), "Win (odds)": st.column_config.NumberColumn(format="percent", help="The bookmaker's price turned into a chance, before removing their margin."),
        "Rounds of history": st.column_config.NumberColumn(format="%.0f", help="Recent rounds count more. Under about 20, treat the rating with caution.")})
    st.caption("Projections blend past round scores with the win odds above." if odds else "Projections use past round scores only. Paste win odds in the sidebar to anchor them to the betting market.")

with tab_l:
    c = st.columns(4)
    count = c[0].number_input("Lineups", 1, 50, 10)
    style = c[1].select_slider("Style", ["Safe", "Balanced", "Bold", "Scenario"], "Balanced",
                               help="Bold chases ceiling and differs more between lineups. Scenario makes each lineup the best one for a single simulated tournament.")
    share = c[2].slider("Most lineups one golfer can be in", 10, 100, 50, 10, format="%d%%") / 100
    floor = c[3].number_input("Lowest total salary", 0, 50000, 0, 500, help="Leave at 0 to let lineups leave salary unspent.")
    sig = (up.file_id, event, tuple(out), cut, n, count, style, share, floor, text, weight)
    if st.button("Build lineups", type="primary"):
        with st.spinner("Building…"):
            st.session_state.built = (sig, lineups.build(t, pts, made, int(count), lineups.STYLES[style.lower()], share, floor))
    if "built" in st.session_state:
        old, L = st.session_state.built
        if old != sig:
            st.caption("Settings changed since these were built.")
        if len(L) < old[5]:
            st.warning(f"Only {len(L)} lineups fit those rules. Try raising the golfer limit or lowering the salary floor.")
        if L and old[:5] == sig[:5]:
            st.dataframe(lineups.summary(t, L, pos, made), hide_index=True, column_config={
                "Salary": st.column_config.NumberColumn(format="$%d"), "Average": st.column_config.NumberColumn(format="%.0f"), "Ceiling": st.column_config.NumberColumn(format="%.0f"),
                "All six make cut": pct("All six make cut"), "Has the winner": pct("Has the winner")})
            st.download_button("Download for DraftKings upload", pd.DataFrame([[t.tag.iat[i] for i in pick] for pick, _, _ in L], columns=["G"] * 6).to_csv(index=False), "golf_lineups.csv")
            st.caption("Scores are simulated DraftKings points, not winnings.")
