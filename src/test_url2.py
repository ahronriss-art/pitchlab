import io, requests, pandas as pd

def build(route, d, year):
    vars = [("all","true"),("hfPT",""),("hfAB",""),("hfBBT",""),("hfPR",""),
      ("hfZ",""),("stadium",""),("hfBBL",""),("hfNewZones",""),
      ("hfGT","R%7CPO%7CS%7C&hfC"),("hfSea",f"{year}%7C"),("hfSit",""),
      ("hfOuts",""),("opponent",""),("pitcher_throws",""),("batter_stands",""),
      ("hfSA",""),("player_type","pitcher"),("hfInfield",""),("team",""),
      ("position",""),("hfOutfield",""),("hfRO",""),("home_road",""),
      ("game_date_gt",d),("game_date_lt",d),("hfFlag",""),("hfPull",""),
      ("metric_1",""),("hfInn",""),("min_pitches","0"),("min_results","0"),
      ("group_by","name"),("sort_col","pitches"),
      ("player_event_sort","h_launch_speed"),("sort_order","desc"),
      ("min_abs","0"),("type","details")]
    q = "&".join(f"{k}={v}" for k,v in vars)
    return f"https://baseballsavant.mlb.com/{route}/csv?{q}"

D = "2026-08-01"
for route in ["statcast-search-minors", "statcast_search"]:
    r = requests.get(build(route, D, 2026), timeout=240)
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    print(f"\n{route}: {len(df):,} rows")
    if len(df):
        print("  games:", df.game_pk.nunique())
        print("  teams:", sorted(df.home_team.dropna().unique())[:12])
        print("  sample:", list(df.player_name.dropna().unique()[:5]))
