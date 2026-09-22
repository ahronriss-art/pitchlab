import sys, json
from datetime import date, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests

LEVELS = {11: "AAA"}
OUT = Path("data/raw_milb"); OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session()

def games_on(d, sid):
    r = S.get("https://statsapi.mlb.com/api/v1/schedule",
              params={"sportId": sid, "date": str(d), "gameType": "R"}, timeout=60)
    r.raise_for_status()
    return [g for dd in r.json().get("dates", []) for g in dd.get("games", [])]

def pull_game(args):
    g, level = args
    pk = g["gamePk"]
    rows = []
    try:
        pbp = S.get(f"https://statsapi.mlb.com/api/v1/game/{pk}/playByPlay", timeout=90).json()
        for play in pbp.get("allPlays", []):
            m = play.get("matchup", {})
            res = play.get("result", {})
            for e in play.get("playEvents", []):
                if not e.get("isPitch"):
                    continue
                pd_ = e.get("pitchData", {}) or {}
                br = pd_.get("breaks", {}) or {}
                co = pd_.get("coordinates", {}) or {}
                det = e.get("details", {}) or {}
                cnt = e.get("count", {}) or {}
                rows.append({
                    "game_pk": pk, "game_date": g["gameDate"][:10],
                    "game_year": int(g["gameDate"][:4]), "level": level,
                    "league": g.get("teams", {}).get("home", {}).get("team", {})
                              .get("league", {}).get("name"),
                    "pitcher": m.get("pitcher", {}).get("id"),
                    "player_name": m.get("pitcher", {}).get("fullName"),
                    "p_throws": m.get("pitchHand", {}).get("code"),
                    "stand": m.get("batSide", {}).get("code"),
                    "pitch_type": det.get("type", {}).get("code"),
                    "velo": pd_.get("startSpeed"),
                    "spin": br.get("spinRate"),
                    "h_break": br.get("breakHorizontal"),
                    "v_break": br.get("breakVerticalInduced"),
                    "extension": pd_.get("extension"),
                    "loc_x": co.get("pX"), "loc_z": co.get("pZ"),
                    "balls": cnt.get("balls"), "strikes": cnt.get("strikes"),
                    "description": det.get("description"),
                    "events": res.get("event"),
                })
    except Exception as ex:
        print(f"  game {pk} failed: {str(ex)[:60]}", flush=True)
    return rows

def do_day(d):
    path = OUT / f"{d}.parquet"
    if path.exists():
        return
    jobs = []
    for sid, level in LEVELS.items():
        try:
            jobs += [(g, level) for g in games_on(d, sid)]
        except Exception as ex:
            print(f"{d} sched {level} failed: {str(ex)[:50]}", flush=True)
    if not jobs:
        print(f"{d}: no games", flush=True)
        return
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(pull_game, jobs):
            rows += r
    if not rows:
        print(f"{d}: no pitches", flush=True)
        return
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    tracked = df.spin.notna().mean() * 100
    print(f"{d}: {len(df):,} pitches from {len(jobs)} games ({tracked:.0f}% tracked)", flush=True)

d = date.fromisoformat(sys.argv[1]); end = date.fromisoformat(sys.argv[2])
while d <= end:
    do_day(d)
    d += timedelta(days=1)
print("ALL DONE", flush=True)
