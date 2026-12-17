"""Pre-signing snapshot for every row in `contracts` -> table `contract_snapshots`.

Nothing on or after signing_date is used: every stat is from games dated
strictly before it (so through the day before signing).

From MLB Stats API game logs (regular season, every MLB season of his career,
so not limited by the pitch data; cached in data/statsapi_gamelogs/):
  pa, k_bb_pct     (strikeouts - walks) / batters faced. Walks include intentional.
  ip               exact innings, from outs recorded
  games, starts
  role             SP if starts >= half his games, else RP

From the pitch data (starts 2021-04-01):
  stuff            mean Stuff on the app's scale (100 = avg MLB pitch). Only seasons
                   2022+ are used: 2021 is graded by models/stuff_model.txt, which
                   was trained on 2021-24 and so has seen post-signing seasons.
                   Each season's model was trained only on earlier seasons, and the
                   fastball baselines use only pre-signing pitches.
  fb_velo          fastball (FF/SI) velo in his last pre-signing season
  velo_trend       fb_velo minus the season before (both with 100+ fastballs)
  pitch_coverage   share of the days between MLB debut and signing inside the pitch
                   data; pitch_data_note says so when it's under 80%. This affects
                   stuff/fb_velo/velo_trend only, not the matching features.

foreign_career   proxy for a pro career outside affiliated ball (NPB/KBO), which no
                 stat here covers; see statsapi.foreign_career. foreign_reason says why.

flag (excludes the contract from the step-3 test): no MLB games before signing,
or under 40 IP.
"""
import datetime as dt, json, pathlib
import duckdb, lightgbm as lgb, numpy as np, pandas as pd
from statsapi import counting, foreign_career

DATA_START = dt.date(2021, 4, 1)
con = duckdb.connect("data/pitchlab.duckdb")
C = con.execute("SELECT * FROM contracts").df()
for col in ('signing_date', 'mlb_debut'):
    C[col] = pd.to_datetime(C[col]).dt.date
ids = ",".join(map(str, C.mlbam_id.unique()))

PEOPLE = json.loads(pathlib.Path("contracts/people.json").read_text())

# ---- Stuff: same features and models as the app ---------------------------------
FEATS = ['velo', 'h_break', 'v_break', 'spin', 'extension', 'velo_diff', 'h_diff', 'v_diff', 'same_hand']
def model_path(season):
    ys = sorted(int(p.stem.split('_')[1]) for p in pathlib.Path("models").glob("stuff_[0-9]*.txt"))
    ok = [y for y in ys if y <= season]
    return f"models/stuff_{ok[-1]}.txt" if ok else "models/stuff_model.txt"

def feats(df):
    fb = (df[df.pitch_type.isin(['FF', 'SI'])].groupby(['pitcher', 'game_year'])[['velo', 'h_break', 'v_break']]
          .mean().add_prefix('fb_').reset_index())
    df = df.merge(fb, on=['pitcher', 'game_year'], how='left')
    df['velo_diff'] = df.velo - df.fb_velo
    df['h_diff'] = df.h_break - df.fb_h_break
    df['v_diff'] = df.v_break - df.fb_v_break
    df['same_hand'] = (df.stand == df.p_throws).astype(int)
    return df

def grade(df):
    df = df.copy()
    df['grade'] = np.nan
    for yr in df.game_year.unique():
        i = df.game_year == yr
        df.loc[i, 'grade'] = -lgb.Booster(model_file=model_path(int(yr))).predict(df.loc[i, FEATS]) * 100
    return df

COLS = "pitcher, game_date, game_year, pitch_type, stand, p_throws, velo, h_break, v_break, spin, extension"
# app scale constants (same as app/lab.py scale()): pooled over all MLB pitches
allp = grade(feats(con.execute(f"SELECT {COLS} FROM clean").df()))
mu = allp.grade.mean()
g = allp.groupby(['pitcher', 'game_year', 'pitch_type']).grade.agg(['mean', 'size'])
sd = g.loc[g['size'] >= 200, 'mean'].std()
del allp
mine = con.execute(f"SELECT {COLS} FROM clean WHERE pitcher IN ({ids})").df()
mine['game_date'] = pd.to_datetime(mine.game_date).dt.date

rows = []
for c in C.itertuples():
    before = lambda d: d[(d.pitcher == c.mlbam_id) & (d.game_date < c.signing_date)]
    debut = c.mlb_debut
    has_debut = debut is not None and not pd.isna(debut) and debut < c.signing_date
    cs = counting(c.mlbam_id, debut if has_debut else None, c.signing_date)
    fc, fc_why = foreign_career(c.mlbam_id, PEOPLE[str(c.mlbam_id)]['birth_date'],
                                debut if has_debut else None, c.signing_date)

    m = before(mine)
    stuff = np.nan
    if len(m):
        mg = feats(m)                       # fastball baselines from pre-signing pitches only
        mg = mg[mg.game_year >= 2022]
        if len(mg):
            stuff = 100 + 10 * (grade(mg).grade.mean() - mu) / sd
    fbs = (m[m.pitch_type.isin(['FF', 'SI'])].groupby('game_year').velo.agg(['mean', 'size'])
           .query('size >= 100'))
    fb_velo = fbs['mean'].iloc[-1] if len(fbs) else np.nan
    trend = fbs['mean'].iloc[-1] - fbs['mean'].iloc[-2] if len(fbs) >= 2 else np.nan

    cov = (max(0, (c.signing_date - max(debut, DATA_START)).days) / (c.signing_date - debut).days
           if has_debut else np.nan)
    flags = []
    if cs['games'] == 0: flags.append("no MLB games before signing")
    elif cs['ip'] < 40: flags.append("under 40 IP")
    note = (f"pitch data covers {cov:.0%} of career (debut {debut}); Stuff/velo partial"
            if cov < 0.8 else None) if has_debut else None
    rows.append(dict(mlbam_id=c.mlbam_id, signing_date=c.signing_date, **cs,
                     foreign_career=fc, foreign_reason=fc_why, stuff=stuff, fb_velo=fb_velo, velo_trend=trend,
                     pitch_coverage=cov, pitch_data_note=note, flag="; ".join(flags) or None))

S = pd.DataFrame(rows)
con.register('S', S)
con.execute("CREATE OR REPLACE TABLE contract_snapshots AS SELECT * FROM S")
out = C[['player_name', 'mlbam_id', 'signing_date']].merge(S, on=['mlbam_id', 'signing_date'])
pd.set_option('display.width', 220)
print(out.drop(columns='mlbam_id').round(2).to_string(index=False))
