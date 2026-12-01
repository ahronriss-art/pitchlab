import duckdb
con = duckdb.connect("data/pitchlab.duckdb")
con.execute("""
CREATE OR REPLACE TABLE milb AS
SELECT game_pk, game_date, game_year, level, pitcher, player_name,
       p_throws, stand, pitch_type, balls, strikes, description, events,
       velo,
       h_break * CASE WHEN p_throws = 'L' THEN -1 ELSE 1 END AS h_break,
       v_break, spin, extension,
       loc_x * CASE WHEN p_throws = 'L' THEN -1 ELSE 1 END AS loc_x, loc_z
FROM read_parquet('data/raw_milb/*.parquet', union_by_name=true)
WHERE pitch_type IS NOT NULL
  AND pitch_type NOT IN ('PO','EP','FO','KN','SC','CS','FA','UN')
  AND velo IS NOT NULL AND spin IS NOT NULL AND h_break IS NOT NULL
  AND level = 'AAA'   -- a few stray Single-A games were downloaded
  -- same plausibility filters as clean.py
  AND velo >= 60 AND spin <= 3500
  AND (extension IS NULL OR extension BETWEEN 4.5 AND 8)
""")
print(con.execute("SELECT game_year, COUNT(*) AS pitches FROM milb GROUP BY 1 ORDER BY 1").df())
print("\nTriple-A average shape by pitch type (2026):")
print(con.execute("""
SELECT pitch_type, COUNT(*) AS n, ROUND(AVG(velo),1) AS velo,
       ROUND(AVG(h_break),1) AS h_break, ROUND(AVG(v_break),1) AS v_break,
       ROUND(AVG(spin),0) AS spin
FROM milb WHERE game_year = 2026 GROUP BY 1 ORDER BY n DESC
""").df())
