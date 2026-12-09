"""Train one Stuff model per season, each on earlier seasons only.

models/stuff_<T>.txt is trained on MLB seasons < T and is the model the app
uses to grade season T (MLB and Triple-A), so every displayed grade is
out-of-sample. The first season has no earlier data; the app falls back to
models/stuff_model.txt for it. One extra model is built for the season after
the last one in the data (trained on all of it); the app uses it for the
Sandbox, and it is unbacktested until that season is played.
Re-run after adding a new season's data.
"""
import duckdb, lightgbm as lgb

con = duckdb.connect("data/pitchlab.duckdb", read_only=True)
df = con.execute("""
SELECT game_year, pitcher, pitch_type, stand, p_throws,
       velo, h_break, v_break, spin, extension, delta_run_exp
FROM clean WHERE delta_run_exp IS NOT NULL
""").df()

# same features as train.py and app/lab.py
fb = (df[df.pitch_type.isin(['FF','SI'])]
      .groupby(['pitcher','game_year'])[['velo','h_break','v_break']]
      .mean().add_prefix('fb_').reset_index())
df = df.merge(fb, on=['pitcher','game_year'], how='left')
df['velo_diff'] = df.velo - df.fb_velo
df['h_diff']    = df.h_break - df.fb_h_break
df['v_diff']    = df.v_break - df.fb_v_break
df['same_hand'] = (df.stand == df.p_throws).astype(int)

FEATS = ['velo','h_break','v_break','spin','extension',
         'velo_diff','h_diff','v_diff','same_hand']

years = sorted(df.game_year.unique())
# years[-1] + 1 is the next, not-yet-played season: trained on every season we have.
# The app uses it for the Sandbox. It has NO backtest until that season's data exists
# to grade it against.
for T in years[1:] + [years[-1] + 1]:
    train = df[df.game_year < T]
    model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05,
                              num_leaves=63, min_child_samples=200, verbose=-1)
    model.fit(train[FEATS], train.delta_run_exp)
    model.booster_.save_model(f"models/stuff_{T}.txt")
    print(f"models/stuff_{T}.txt  trained on {years[0]}-{T-1}  ({len(train):,} pitches)", flush=True)
print(f"{years[0]} has no earlier seasons: app uses models/stuff_model.txt")
