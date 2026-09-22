import io, requests, pandas as pd
D = "2026-08-01"
BASE = ("https://baseballsavant.mlb.com/statcast-search-minors/csv?"
        f"hfGT=R%7C&hfSea=2026%7C&player_type=pitcher&game_date_gt={D}&game_date_lt={D}"
        "&hfFlag=is%5C.%5C.tracked%7C&hfLevel=AAA%7C&min_pitches=0"
        "&min_results=0&min_pas=0&sort_col=pitches&sort_order=desc"
        "&chk_is..tracked=on")

tests = {
 "no type, group=name":     BASE + "&group_by=name",
 "type=details only":       BASE + "&type=details",
 "all=true + details":      BASE + "&all=true&type=details",
 "group=name + all + det":  BASE + "&group_by=name&all=true&type=details",
 "no group, all=true":      BASE + "&all=true",
}
for name, u in tests.items():
    try:
        df = pd.read_csv(io.StringIO(requests.get(u, timeout=240).text), low_memory=False)
        kind = "PITCH-LEVEL" if 'release_speed' in df.columns else "summary"
        print(f"{name:26s} {len(df):>7,} rows  {kind}")
        if len(df) and kind == "PITCH-LEVEL":
            print("      sample:", list(df.player_name.dropna().unique()[:4]))
    except Exception as e:
        print(f"{name:26s} error {str(e)[:60]}")
