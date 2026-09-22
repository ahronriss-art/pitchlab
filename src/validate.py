import duckdb, numpy as np, pandas as pd, lightgbm as lgb

con = duckdb.connect("data/pitchlab.duckdb")
model = lgb.Booster(model_file="data/stuff_model.txt")

df = con.execute("""
SELECT game_year, pitcher, player_name, pitch_type, stand, p_throws,
       velo, h_break, v_break, spin, extension, rel_side, rel_height,
       delta_run_exp
FROM clean WHERE delta_run_exp IS NOT NULL
""").df()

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
df['grade'] = -model.predict(df[FEATS]) * 100   # higher = better
df['half'] = np.arange(len(df)) % 2

# TEST 1: does the grade agree with itself?
h = (df.groupby(['pitcher','game_year','half']).agg(g=('grade','mean'), n=('grade','size'))
       .reset_index().pivot_table(index=['pitcher','game_year'], columns='half',
                                  values=['g','n']))
h.columns = ['g0','g1','n0','n1']
h = h[(h.n0 > 250) & (h.n1 > 250)]
print(f"TEST 1 reliability: {h.g0.corr(h.g1):.3f}   (want > 0.7)   n={len(h)}")

# TEST 2: does this year's stuff predict next year's results?
s = (df.groupby(['pitcher','game_year'])
       .agg(grade=('grade','mean'), actual=('delta_run_exp','mean'), n=('grade','size'))
       .reset_index())
s = s[s.n > 500]
s['actual'] = -s.actual * 100
nxt = s.copy(); nxt['game_year'] -= 1
m = s.merge(nxt[['pitcher','game_year','actual']], on=['pitcher','game_year'],
            suffixes=('','_next'))
print(f"TEST 2 stuff -> next-year results: {m.grade.corr(m.actual_next):.3f}   n={len(m)}")
print(f"        this-year results -> next: {m.actual.corr(m.actual_next):.3f}   (must beat this)")
