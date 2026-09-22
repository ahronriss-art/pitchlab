import requests

LEVELS = {11:"Triple-A", 12:"Double-A", 13:"High-A", 14:"Single-A"}

for sid, name in LEVELS.items():
    try:
        sched = requests.get("https://statsapi.mlb.com/api/v1/schedule",
            params={"sportId": sid, "date": "2026-08-01"}, timeout=60).json()
        games = [g for d in sched.get("dates", []) for g in d.get("games", [])]
        if not games:
            print(f"{name:10s} no games"); continue
        pk = games[0]["gamePk"]
        pbp = requests.get(f"https://statsapi.mlb.com/api/v1/game/{pk}/playByPlay",
                           timeout=60).json()
        pit = [e for p in pbp.get("allPlays", []) for e in p.get("playEvents", [])
               if e.get("isPitch")]
        spin = sum(1 for p in pit if p.get("pitchData", {}).get("breaks", {}).get("spinRate"))
        pct = 100*spin/len(pit) if pit else 0
        print(f"{name:10s} {len(games):>2} games | {len(pit):>3} pitches | {pct:.0f}% tracked")
    except Exception as e:
        print(f"{name:10s} error {str(e)[:50]}")
