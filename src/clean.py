import duckdb
con = duckdb.connect("data/pitchlab.duckdb")
con.execute("""
CREATE OR REPLACE TABLE clean AS
SELECT
  game_pk, game_date, game_year, pitcher, player_name, p_throws, stand,
  pitch_type, balls, strikes, description, events, delta_run_exp,
  release_speed        AS velo,
  pfx_x * -12 * CASE WHEN p_throws = 'L' THEN -1 ELSE 1 END AS h_break,
  pfx_z * 12           AS v_break,
  release_spin_rate    AS spin,
  release_extension    AS extension,
  release_pos_x * CASE WHEN p_throws = 'L' THEN -1 ELSE 1 END AS rel_side,
  release_pos_z        AS rel_height,
  plate_x * CASE WHEN p_throws = 'L' THEN -1 ELSE 1 END AS loc_x,
  plate_z              AS loc_z
FROM pitches
WHERE pitch_type IS NOT NULL
  AND pitch_type NOT IN ('PO','EP','FO','KN','SC','CS','FA','UN')
  AND velo IS NOT NULL AND h_break IS NOT NULL AND spin IS NOT NULL
  -- physically implausible / not real pitching: position players lobbing (< 60 mph),
  -- tracking glitches (spin > 3500, extension outside 4.5-8 ft; missing extension is kept)
  AND velo >= 60 AND spin <= 3500
  AND (extension IS NULL OR extension BETWEEN 4.5 AND 8)
""")
print(con.execute("SELECT COUNT(*) AS clean_pitches FROM clean").df())
print("\nAverage shape by pitch type (2026):")
print(con.execute("""
SELECT pitch_type,
       COUNT(*) AS n,
       ROUND(AVG(velo),1) AS velo,
       ROUND(AVG(h_break),1) AS h_break,
       ROUND(AVG(v_break),1) AS v_break,
       ROUND(AVG(spin),0) AS spin
FROM clean WHERE game_year = 2026
GROUP BY 1 ORDER BY n DESC
""").df())
