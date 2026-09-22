import io, requests, pandas as pd

D = "2026-08-01"
B = "https://baseballsavant.mlb.com/statcast-search-minors/csv"

def url(level, flag):
    return (f"{B}?all=true&hfPT=&hfAB=&hfGT=R%7C&hfPR=&hfZ=&hfStadium=&hfBBL="
            f"&hfNewZones=&hfPull=&hfC=&hfSea=2026%7C&hfSit=&player_type=pitcher"
            f"&hfOuts=&hfOpponent=&pitcher_throws=&batter_stands=&hfSA="
            f"&game_date_gt={D}&game_date_lt={D}&hfMo=&hfTeam=&home_road=&hfRO="
            f"&position=&hfInn=&hfBBT=&hfFlag={flag}&hfLevel={level}&metric_1="
            f"&hfTeamAffiliate=&hfOpponentAffiliate=&group_by=name&min_pitches=0"
            f"&min_results=0&min_pas=0&sort_col=pitches"
            f"&player_event_sort=api_p_release_speed&sort_order=desc&type=details")

tests = {
 "escaped flag + AAA": url("AAA%7C", "is%5C.%5C.tracked%7C"),
 "raw flag + AAA":     url("AAA%7C", "is\\.\\.tracked%7C"),
 "AAA only":           url("AAA%7C", ""),
}

for name, u in tests.items():
    try:
        df = pd.read_csv(io.StringIO(requests.get(u, timeout=240).text), low_memory=False)
        print(f"{name}: {len(df):,} rows")
        if len(df):
            print("   teams:", sorted(df.home_team.dropna().astype(str).unique())[:10])
            print("   sample:", list(df.player_name.dropna().unique()[:4]))
    except Exception as e:
        print(f"{name}: error {e}")
