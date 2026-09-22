import io, requests, pandas as pd
D = "2026-08-01"
u = ("https://baseballsavant.mlb.com/statcast-search-minors/csv?"
     f"hfGT=R%7C&hfSea=2026%7C&player_type=pitcher&game_date_gt={D}&game_date_lt={D}"
     "&hfFlag=is%5C.%5C.tracked%7C&hfLevel=AAA%7C&group_by=name&min_pitches=0"
     "&min_results=0&min_pas=0&sort_col=pitches&sort_order=desc"
     "&chk_is..tracked=on&type=details&all=true")
df = pd.read_csv(io.StringIO(requests.get(u, timeout=240).text), low_memory=False)
print(f"{len(df):,} rows, {len(df.columns)} cols")
if len(df):
    print("games:", df.game_pk.nunique())
    print("sample:", list(df.player_name.dropna().unique()[:6]))
    for c in ['release_speed','release_spin_rate','release_extension','pfx_x','pfx_z','delta_run_exp']:
        print(f"  {c:22s} {df[c].notna().sum():,}" if c in df else f"  {c:22s} MISSING")
