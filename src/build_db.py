import duckdb
con = duckdb.connect("data/pitchlab.duckdb")
con.execute("""
CREATE OR REPLACE TABLE pitches AS
SELECT * FROM read_parquet('data/raw/*.parquet', union_by_name=true)
""")
print("\nPitches per season:")
print(con.execute("SELECT game_year, COUNT(*) AS pitches FROM pitches GROUP BY 1 ORDER BY 1").df())
print("\nHardest average four-seam fastball (min 300 pitches, 2026):")
print(con.execute("""
SELECT player_name, ROUND(AVG(release_speed),1) AS avg_mph, COUNT(*) AS pitches
FROM pitches WHERE pitch_type = 'FF' AND game_year = 2026
GROUP BY 1 HAVING COUNT(*) >= 300
ORDER BY avg_mph DESC LIMIT 10
""").df())
