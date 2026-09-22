import io, requests, pandas as pd

D = "2026-08-01"
BASE = "https://baseballsavant.mlb.com/statcast-search-minors/csv"

variants = {
 "A: with season": f"{BASE}?all=true&hfGT=R%7C&hfSea=2026%7C&hfLevel=AAA%7C&player_type=pitcher&game_date_gt={D}&game_date_lt={D}&min_pitches=0&min_results=0&min_pas=0&group_by=name&sort_col=pitches&player_event_sort=api_p_release_speed&sort_order=desc&type=details",
 "B: season + tracked": f"{BASE}?all=true&hfGT=R%7C&hfSea=2026%7C&hfLevel=AAA%7C&hfFlag=is..tracked%7C&player_type=pitcher&game_date_gt={D}&game_date_lt={D}&min_pitches=0&min_results=0&min_pas=0&group_by=name&sort_col=pitches&player_event_sort=api_p_release_speed&sort_order=desc&type=details",
 "C: no level filter": f"{BASE}?all=true&hfGT=R%7C&hfSea=2026%7C&player_type=pitcher&game_date_gt={D}&game_date_lt={D}&min_pitches=0&min_results=0&min_pas=0&group_by=name&sort_col=pitches&player_event_sort=api_p_release_speed&sort_order=desc&type=details",
}

for name, url in variants.items():
    try:
        r = requests.get(url, timeout=180)
        txt = r.text
        if len(txt.strip()) < 50:
            print(f"{name}: EMPTY (status {r.status_code})")
            continue
        df = pd.read_csv(io.StringIO(txt), low_memory=False)
        print(f"{name}: {len(df):,} rows, {len(df.columns)} columns")
        if len(df):
            for c in ['release_speed','release_spin_rate','release_extension','pfx_x','delta_run_exp']:
                print(f"     {c:22s} {df[c].notna().sum():,}" if c in df else f"     {c:22s} MISSING")
    except Exception as e:
        print(f"{name}: error - {e}")
