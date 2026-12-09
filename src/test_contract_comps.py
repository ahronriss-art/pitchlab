"""Step 3: does matching on pre-signing profile predict extension AAV?

Leave-one-out: for each contract, standardize the matching features on the OTHER
contracts only, take its k=10 nearest (Euclidean) on
age / service time / role / K-BB% / innings, and predict its AAV as the mean of
their AAVs, adjusted to its signing year by MLB salary growth (contracts/inflation.csv:
MLBPA average player salary per season, via AP; 2020 at full-season pay;
2026 estimated as 2025 x the 2026/2025 opening-day ratio, until MLBPA publishes it).
Baseline: the mean adjusted AAV of the other contracts in the same service-time
bucket (0-1, 1-2, 2-3 years; all others if the bucket is empty).

Contracts whose snapshot is flagged (no MLB games before signing, or <40 IP) are
excluded. K-BB%, innings and role come from Stats API game logs covering the whole
pre-signing career, so thin pitch-data coverage does not exclude a contract.

PASS requires all of: n >= MIN_N, comp MAE below baseline MAE with a bootstrap 95% CI
on (baseline MAE - comp MAE) above 0, and comp correlation above baseline correlation.
Below MIN_N the script reports the numbers but gives no verdict.
"""
import duckdb, numpy as np, pandas as pd

K, MIN_N, BOOT = 10, 30, 5000
FEATS = ['age_at_signing', 'service_years', 'is_sp', 'k_bb_pct', 'ip']

con = duckdb.connect("data/pitchlab.duckdb", read_only=True)
d = con.execute("""
SELECT c.player_name, c.signing_date, c.age_at_signing, c.service_years, c.aav_m,
       s.role, s.k_bb_pct, s.ip, s.flag
FROM contracts c JOIN contract_snapshots s USING (mlbam_id, signing_date)
""").df()
idx = pd.read_csv("contracts/inflation.csv").set_index('year').mlb_avg_salary
d['year'] = pd.to_datetime(d.signing_date).dt.year
d['is_sp'] = (d.role == 'SP').astype(float)
d['bucket'] = d.service_years.clip(upper=2.999).astype(int)

excluded = d[d.flag.notna()]
d = d[d.flag.isna()].reset_index(drop=True)
print(f"{len(d)} contracts usable, {len(excluded)} excluded:")
for r in excluded.itertuples():
    print(f"  {r.player_name} ({r.signing_date:%Y-%m-%d}): {r.flag}")

n = len(d)
if n < 3:
    raise SystemExit(f"\nNOT RUN: need at least 3 usable contracts for leave-one-out, have {n}.")

pred_comp, pred_base = [], []
for i in range(n):
    o = d.drop(index=i)
    adj = o.aav_m * idx[d.year[i]] / o.year.map(idx)          # others in target's dollars
    mu, sd = o[FEATS].mean(), o[FEATS].std().replace(0, 1).fillna(1)
    z = (o[FEATS] - mu) / sd
    zi = (d.loc[i, FEATS] - mu) / sd
    dist = np.sqrt(((z - zi) ** 2).sum(axis=1))
    nn = dist.nsmallest(min(K, len(o))).index
    pred_comp.append(adj[nn].mean())
    same = o.bucket == d.bucket[i]
    pred_base.append(adj[same].mean() if same.any() else adj.mean())

d['pred_comp'], d['pred_base'] = pred_comp, pred_base
y, pc, pb = d.aav_m.values, d.pred_comp.values, d.pred_base.values
r = lambda a, b: np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
mae = lambda p: np.abs(p - y).mean()

print(f"\nk = {min(K, n - 1)} comps per contract (target k = {K})")
print(d[['player_name', 'aav_m', 'pred_comp', 'pred_base']].round(2).to_string(index=False))
print(f"\n            corr    MAE ($M)")
print(f"comps     {r(pc, y):6.3f}   {mae(pc):6.2f}")
print(f"baseline  {r(pb, y):6.3f}   {mae(pb):6.2f}")

rng = np.random.default_rng(0)
diffs = [np.abs(pb[s] - y[s]).mean() - np.abs(pc[s] - y[s]).mean()
         for s in (rng.integers(0, n, n) for _ in range(BOOT))]
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"baseline MAE - comps MAE: {mae(pb) - mae(pc):+.2f}  (95% CI {lo:+.2f} to {hi:+.2f})")

if n < MIN_N:
    print(f"\nNO VERDICT: {n} usable contracts; the test needs at least {MIN_N}. "
          f"With k={K}, fewer than ~{K * 3} contracts means every 'comp set' is most of the pool.")
else:
    ok = lo > 0 and r(pc, y) > r(pb, y)
    print("\nPASS" if ok else "\nFAIL")
