"""Derive the Triple-A -> MLB feature correction and save models/aaa_offsets.json.

Triple-A tracking (Stats API) reads slightly low versus Statcast for the same
pitcher and pitch. Matched on pitcher + season + pitch type thrown >= 100 times
at both levels:
  - velo, spin, extension: a constant offset, the same across pitch types,
    so they get an additive correction (mean MLB - AAA).
  - h_break, v_break: MLB reads MORE movement in whichever direction the pitch
    already breaks (arm-side pitches more arm-side, sweepers more glove-side),
    so a single additive shift is wrong; they get a scale factor, fit by least
    squares through the origin (MLB = k * AAA).
The app applies this to Triple-A features before grading. Re-run after adding
a season of data.
"""
import json, duckdb

MIN_N = 100
con = duckdb.connect("data/pitchlab.duckdb", read_only=True)
C = ['velo', 'h_break', 'v_break', 'spin', 'extension']
agg = ", ".join(f"AVG({c}) AS {c}" for c in C)
j = con.execute(f"""
WITH m AS (SELECT pitcher, game_year, pitch_type, COUNT(*) n, {agg}
           FROM clean WHERE delta_run_exp IS NOT NULL GROUP BY ALL HAVING n >= {MIN_N}),
     a AS (SELECT pitcher, game_year,
                  CASE WHEN pitch_type = 'FT' THEN 'SI' ELSE pitch_type END AS pitch_type,
                  COUNT(*) n, {agg}
           FROM milb WHERE level = 'AAA' GROUP BY ALL HAVING n >= {MIN_N})
SELECT {", ".join(f"m.{c} AS {c}_m, a.{c} AS {c}_a" for c in C)}
FROM m JOIN a USING (pitcher, game_year, pitch_type)
""").df()

out = {
    "add":   {c: round(float((j[c+'_m'] - j[c+'_a']).mean()), 4) for c in ['velo', 'spin', 'extension']},
    "scale": {c: round(float((j[c+'_m'] * j[c+'_a']).sum() / (j[c+'_a']**2).sum()), 5)
              for c in ['h_break', 'v_break']},
    "pairs": len(j),
}
with open("models/aaa_offsets.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
