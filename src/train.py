import duckdb, numpy as np, lightgbm as lgb

con = duckdb.connect("data/pitchlab.duckdb")
df = con.execute("""
SELECT game_year, pitcher, player_name, pitch_type, stand, p_throws,
       velo, h_break, v_break, spin, extension, rel_side, rel_height,
       delta_run_exp
FROM clean WHERE delta_run_exp IS NOT NULL
""").df()

# compare each pitch to that pitcher-season's own fastball
fb = (df[df.pitch_type.isin(['FF','SI'])]
      .groupby(['pitcher','game_year'])[['velo','h_break','v_break']]
      .mean().add_prefix('fb_').reset_index())
df = df.merge(fb, on=['pitcher','game_year'], how='left')
df['velo_diff'] = df.velo - df.fb_velo
df['h_diff']    = df.h_break - df.fb_h_break
df['v_diff']    = df.v_break - df.fb_v_break

# righty vs righty, or lefty vs lefty
df['same_hand'] = (df.stand == df.p_throws).astype(int)

FEATS = ['velo','h_break','v_break','spin','extension',
         'velo_diff','h_diff','v_diff','same_hand']

train = df[df.game_year <= 2024]
test  = df[df.game_year >= 2025]
print(f"train {len(train):,} pitches | test {len(test):,} pitches")

model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05,
                          num_leaves=63, min_child_samples=200, verbose=-1)
model.fit(train[FEATS], train.delta_run_exp)

pred = model.predict(test[FEATS])
base = np.full(len(test), train.delta_run_exp.mean())
mse_model = ((pred - test.delta_run_exp)**2).mean()
mse_base  = ((base - test.delta_run_exp)**2).mean()
print(f"\nmodel error   {mse_model:.5f}")
print(f"baseline error {mse_base:.5f}")
print("BETTER than baseline" if mse_model < mse_base else "WORSE - do not use")

print("\nWhat the model leans on most:")
for f, i in sorted(zip(FEATS, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:12s} {i}")

model.booster_.save_model("data/stuff_model.txt")
print("\nmodel saved")
