import os, re, duckdb
from groq import Groq

SCHEMA = """
Two DuckDB tables of pitch-by-pitch baseball data.

clean  -- MLB pitches, 2021-2026, ~4.17M rows
  game_date DATE, game_year INT, pitcher INT, player_name TEXT (format 'Last, First'),
  p_throws TEXT ('L'/'R'), stand TEXT (batter side), pitch_type TEXT,
  balls INT, strikes INT, description TEXT (pitch result), events TEXT (PA result),
  delta_run_exp DOUBLE (run value; NEGATIVE is good for the pitcher),
  velo DOUBLE (mph), h_break DOUBLE (inches, + = arm side), v_break DOUBLE (inches, + = ride),
  spin DOUBLE (rpm), extension DOUBLE (ft), loc_x DOUBLE, loc_z DOUBLE

milb  -- Triple-A pitches, 2023-2026, ~2.67M rows. Same columns EXCEPT no delta_run_exp.
  Also has level TEXT (always 'AAA').

pitch_type codes: FF=4-seam, SI=sinker, FC=cutter, SL=slider, ST=sweeper,
CU=curveball, KC=knuckle curve, CH=changeup, FS=splitter, SV=slurve

Notes:
- A whiff is description IN ('swinging_strike','swinging_strike_blocked').
- Always require a minimum sample (e.g. HAVING COUNT(*) >= 100) for per-pitcher averages.
- Lefty movement is already mirrored, so L and R are directly comparable.
"""

def ask(question: str, db="data/pitchlab.duckdb"):
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        max_tokens=800,
        messages=[
            {"role": "system",
             "content": f"You write DuckDB SQL.\n{SCHEMA}\n"
                        "Return ONLY a SQL query: no explanation, no markdown fences. "
                        "SELECT statements only. Always LIMIT 50 or fewer. "
                        "Round averages to 1 decimal."},
            {"role": "user", "content": question},
        ])
    sql = resp.choices[0].message.content.strip()
    sql = re.sub(r"^```(?:sql)?|```$", "", sql, flags=re.M).strip()

    if not re.match(r"(?is)^\s*(with|select)\b", sql):
        raise ValueError("Model did not return a SELECT query.")
    if re.search(r"(?i)\b(insert|update|delete|drop|create|alter|attach|copy)\b", sql):
        raise ValueError("Query tried to modify data; blocked.")

    con = duckdb.connect(db, read_only=True)
    try:
        df = con.execute(sql).df()
    finally:
        con.close()

    df = df.drop(columns=[c for c in ("pitcher", "batter", "game_pk") if c in df.columns])

    summary = ""
    if len(df):
        preview = df.head(10).to_string(index=False)
        try:
            s2 = client.chat.completions.create(
                model="openai/gpt-oss-120b", max_tokens=200,
                messages=[{"role": "system",
                           "content": "Summarize these baseball query results in 1-2 short "
                                      "sentences. Use only the numbers shown. No preamble."},
                          {"role": "user",
                           "content": f"Question: {question}\n\nResults:\n{preview}"}])
            summary = s2.choices[0].message.content.strip()
        except Exception:
            pass

    return sql, df, summary
