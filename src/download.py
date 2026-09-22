import sys, io
from datetime import date, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests

URL = ("https://baseballsavant.mlb.com/statcast_search/csv?all=true"
       "&hfGT=R%7C&player_type=pitcher&game_date_gt={d}&game_date_lt={d}"
       "&min_pitches=0&min_results=0&group_by=name&sort_col=pitches"
       "&player_event_sort=api_p_release_speed&sort_order=desc&type=details")
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

def get_day(d):
    path = OUT / f"{d}.parquet"
    if path.exists():
        return
    for attempt in range(3):
        try:
            r = requests.get(URL.format(d=d), timeout=300)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), low_memory=False)
            if df.empty:
                print(f"{d}: no games", flush=True)
                return
            if len(df) >= 25000:
                print(f"{d}: WARNING - data may be cut off", flush=True)
            df.to_parquet(path, index=False)
            print(f"{d}: {len(df):,} pitches saved", flush=True)
            return
        except Exception as e:
            if attempt == 2:
                print(f"{d}: FAILED after 3 tries ({e})", flush=True)

days = []
d = date.fromisoformat(sys.argv[1])
end = date.fromisoformat(sys.argv[2])
while d <= end:
    days.append(d)
    d += timedelta(days=1)

with ThreadPoolExecutor(max_workers=3) as pool:
    pool.map(get_day, days)
print("ALL DONE", flush=True)
