import duckdb, numpy as np, lightgbm as lgb

con = duckdb.connect("data/pitchlab.duckdb")
df = con.execute("""
SELECT game_year, pitcher, pitch_type, stand, p_throws,
       velo, h_break, v_break, spin, extension, rel_side, rel_height, delta_run_exp
FROM clean WHERE delta_run_exp IS NOT NULL
""").df()

fb = (df[df.pitch_type.isin(['FF','SI'])]
      .groupby(['pitcher','game_year'])[['velo','h_break','v_break']]
      .mean().add_prefix('fb_').reset_index())
df = df.merge(fb, on=['pitcher','game_year'], how='left')
df['velo_diff'] = df.velo - df.fb_velo
df['h_diff'] = df.h_break - df.fb_h_break
df['v_diff'] = df.v_break - df.fb_v_break
df['same_hand'] = (df.stand == df.p_throws).astype(int)

train = df[df.game_year <= 2024]
test  = df[df.game_year >= 2025]

def run(feats, label):
    m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05,
                          num_leaves=63, min_child_samples=200, verbose=-1)
    m.fit(train[feats], train.delta_run_exp)
    s = df.copy()
    s['grade'] = -m.predict(s[feats]) * 100
    g = (s.groupby(['pitcher','game_year'])
           .agg(grade=('grade','mean'), actual=('delta_run_exp','mean'), n=('grade','size'))
           .reset_index())
    g = g[g.n > 500]; g['actual'] = -g.actual * 100
    nxt = g.copy(); nxt['game_year'] -= 1
    mm = g.merge(nxt[['pitcher','game_year','actual']], on=['pitcher','game_year'],
                 suffixes=('','_next'))
    print(f"{label:22s} predicts next year: {mm.grade.corr(mm.actual_next):.3f}")

WITH = ['velo','h_break','v_break','spin','extension','rel_side','rel_height',
        'velo_diff','h_diff','v_diff','same_hand']
WITHOUT = ['velo','h_break','v_break','spin','extension',
           'velo_diff','h_diff','v_diff','same_hand']

run(WITH, "with release point")
run(WITHOUT, "without release point")
print("\nthis-year results baseline: 0.258")
