import requests

# sportId 11 = Triple-A
sched = requests.get("https://statsapi.mlb.com/api/v1/schedule",
    params={"sportId": 11, "date": "2026-08-01"}, timeout=60).json()
games = [g for d in sched.get("dates", []) for g in d.get("games", [])]
print(f"Triple-A games on 2026-08-01: {len(games)}")
if not games:
    raise SystemExit("no games found")

pk = games[0]["gamePk"]
print("checking game", pk, games[0]["teams"]["away"]["team"]["name"],
      "at", games[0]["teams"]["home"]["team"]["name"])

pbp = requests.get(f"https://statsapi.mlb.com/api/v1/game/{pk}/playByPlay", timeout=60).json()
pitches = [e for p in pbp.get("allPlays", []) for e in p.get("playEvents", [])
           if e.get("isPitch")]
print(f"pitches in game: {len(pitches)}")

tracked = [p for p in pitches if p.get("pitchData", {}).get("breaks", {}).get("spinRate")]
print(f"pitches with spin data: {len(tracked)}")

if tracked:
    d = tracked[0]["pitchData"]
    print("\nsample pitch:")
    print("  velo     ", d.get("startSpeed"))
    print("  spin     ", d["breaks"].get("spinRate"))
    print("  h-break  ", d["breaks"].get("breakHorizontal"))
    print("  v-break  ", d["breaks"].get("breakVerticalInduced"))
    print("  extension", d.get("extension"))
    print("  type     ", tracked[0].get("details", {}).get("type", {}).get("description"))
