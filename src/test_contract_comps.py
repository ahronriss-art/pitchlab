"""Step 3: does matching on pre-signing profile predict extension AAV?

Leave-one-out: for each contract, match it to its k=10 nearest OTHER contracts
(features z-scored on the others only) and predict its AAV as the mean of their
AAVs, adjusted to its signing year by MLB average salary growth.
Baseline: the mean adjusted AAV of the other contracts in the same service-time
bucket (0-1, 1-2, 2-3 years; all others if the bucket is empty).

Feature selection: base features are age / service time / role / K-BB% / innings.
Candidates 'years' (contract length) and 'is_foreign' (foreign_career proxy) are
each tested by adding them to the base set. A candidate that raises holdout MAE
is dropped. The final set is base + the survivors.

PASS (final set) requires all of: n >= MIN_N, comp MAE below baseline MAE with a
bootstrap 95% CI on (baseline MAE - comp MAE) above 0, and comp correlation above
baseline correlation. Below MIN_N the script reports the numbers but gives no verdict.

Range calibration: with the final features, every symmetric percentile pair
(p, 100-p), p = 0, 2.5, ..., 45, of the held-out comps' AAVs is checked; the
narrowest pair whose coverage of actual AAVs is >= TARGET_COVERAGE is used,
unless comps.FIXED_PCT sets the pair (currently 2.5-97.5, the user's choice).
This is tuned on the same holdout it is scored on, so true coverage on new deals
is likely somewhat lower. Results go to contracts/comps_accuracy.json and the
chosen features to contracts/comps_features.json, which value_contract.py reads.
"""
import datetime as dt, json, warnings
import duckdb, numpy as np, pandas as pd
from comps import (K, DEFAULT_PCT, TARGET_COVERAGE, FIXED_PCT, BASE_FEATS, CANDIDATE_FEATS, ACCURACY, FEATS_FILE,
                   deflator, load_pool, match, summarize)

warnings.simplefilter('ignore', FutureWarning)
MIN_N, BOOT, RECENT = 30, 5000, 2018

con = duckdb.connect("data/pitchlab.duckdb", read_only=True)
d = load_pool(con)
idx = deflator()
excluded = d[d.flag.notna()]
d = d[d.flag.isna()].reset_index(drop=True)
print(f"{len(d)} contracts usable, {len(excluded)} excluded:")
for r in excluded.itertuples():
    print(f"  {r.player_name} ({r.signing_date:%Y-%m-%d}): {r.flag}")
n = len(d)
if n < 3:
    raise SystemExit(f"\nNOT RUN: need at least 3 usable contracts for leave-one-out, have {n}.")

y = d.aav_m.values
recent = (d.year >= RECENT).values
r_ = lambda a, b: np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan
mae = lambda p, m=slice(None): np.abs(p[m] - y[m]).mean()

# baseline (does not depend on features)
pb = []
for i in range(n):
    o = d.drop(index=i)
    adj = o.aav_m * idx[d.year[i]] / o.year.map(idx)
    same = o.bucket == d.bucket[i]
    pb.append(adj[same].mean() if same.any() else adj.mean())
pb = np.array(pb)


def loo(feats, pct=DEFAULT_PCT):
    pc, lo, hi, comp_aavs = [], [], [], []
    for i in range(n):
        c = match(d.drop(index=i), d.loc[i], feats, d.year[i], K, idx)
        s = summarize(c, pct)
        pc.append(s['mean']); lo.append(s['low']); hi.append(s['high'])
        comp_aavs.append(c.adj_aav_m.values)
    pc, lo, hi = map(np.array, (pc, lo, hi))
    return dict(pred=pc, lo=lo, hi=hi, comp_aavs=comp_aavs, corr=r_(pc, y), mae=mae(pc),
                corr_recent=r_(pc[recent], y[recent]), mae_recent=mae(pc, recent),
                cover=((y >= lo) & (y <= hi)).mean(),
                cover_recent=((y >= lo) & (y <= hi))[recent].mean(),
                width=np.median(hi - lo))


print(f"\nk = {min(K, n - 1)} comps; 'in range' here uses the {DEFAULT_PCT[0]}th-{DEFAULT_PCT[1]}th percentile")
print(f"{'features':28s} {'corr':>6s} {'MAE':>6s} | {RECENT}+: {'corr':>6s} {'MAE':>6s} | "
      f"{'in range':>8s} {f'{RECENT}+':>6s} {'med width':>9s}")
print(f"{'baseline (service bucket)':28s} {r_(pb, y):6.3f} {mae(pb):6.2f} |        "
      f"{r_(pb[recent], y[recent]):6.3f} {mae(pb, recent):6.2f} |")
variants = {'base': BASE_FEATS}
variants.update({f'base + {f}': BASE_FEATS + [f] for f in CANDIDATE_FEATS})
variants['base + ' + ' + '.join(CANDIDATE_FEATS)] = BASE_FEATS + CANDIDATE_FEATS
res = {}
for name, feats in variants.items():
    m = res[name] = loo(feats)
    print(f"{name:28s} {m['corr']:6.3f} {m['mae']:6.2f} |        {m['corr_recent']:6.3f} "
          f"{m['mae_recent']:6.2f} | {m['cover']:8.0%} {m['cover_recent']:6.0%} {m['width']:9.2f}")

keep = []
print()
for f in CANDIDATE_FEATS:
    b, w = res['base'], res[f'base + {f}']
    if w['mae'] > b['mae']:
        print(f"DROP {f}: holdout MAE {b['mae']:.2f} -> {w['mae']:.2f} (worse)")
    else:
        keep.append(f)
        note = "" if w['corr'] >= b['corr'] else f" (but corr {b['corr']:.3f} -> {w['corr']:.3f})"
        print(f"KEEP {f}: holdout MAE {b['mae']:.2f} -> {w['mae']:.2f}{note}")
final = BASE_FEATS + keep
fm = res['base'] if not keep else res['base + ' + ' + '.join(keep)]
pc = fm['pred']

# ---- range calibration (final features) ----
print(f"\nRange calibration (target coverage {TARGET_COVERAGE:.0%}):")
print(f"  {'pct pair':>12s} {'coverage':>8s} {f'{RECENT}+':>6s} {'med width':>9s}")
cal = []
for p in np.arange(0, 47.5, 2.5):
    pair = (float(p), float(100 - p))
    b = np.array([np.percentile(a, pair) for a in fm['comp_aavs']])
    inside = (y >= b[:, 0]) & (y <= b[:, 1])
    cal.append(dict(pair=pair, cover=inside.mean(), cover_recent=inside[recent].mean(),
                    width=np.median(b[:, 1] - b[:, 0]), lo=b[:, 0], hi=b[:, 1]))
    print(f"  {p:5.1f}-{100 - p:5.1f} {inside.mean():8.0%} {inside[recent].mean():6.0%} "
          f"{np.median(b[:, 1] - b[:, 0]):9.2f}")
if FIXED_PCT:
    chosen = next(c for c in cal if c['pair'] == tuple(map(float, FIXED_PCT)))
    rule = "set by user from the holdout calibration table"
else:
    ok = [c for c in cal if c['cover'] >= TARGET_COVERAGE]
    chosen = max(ok, key=lambda c: c['pair'][0]) if ok else cal[0]
    rule = f"narrowest pair covering >= {TARGET_COVERAGE:.0%}"
    if not ok:
        print(f"  NO percentile pair reaches {TARGET_COVERAGE:.0%}; using min-max of the comps")
print(f"  chosen ({rule}): {chosen['pair'][0]:g}th-{chosen['pair'][1]:g}th percentile, "
      f"coverage {chosen['cover']:.0%} ({chosen['cover_recent']:.0%} for {RECENT}+)")
fm['lo'], fm['hi'], fm['cover'], fm['cover_recent'] = (chosen['lo'], chosen['hi'],
                                                        chosen['cover'], chosen['cover_recent'])

d['pred_comp'], d['pred_base'], d['range_lo'], d['range_hi'] = pc, pb, fm['lo'], fm['hi']
print(f"\nFinal features: {final}")
print(d[['player_name', 'year', 'aav_m', 'pred_comp', 'range_lo', 'range_hi', 'pred_base']]
      .round(2).to_string(index=False))

rng = np.random.default_rng(0)
diffs = [np.abs(pb[s] - y[s]).mean() - np.abs(pc[s] - y[s]).mean()
         for s in (rng.integers(0, n, n) for _ in range(BOOT))]
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"\n            corr    MAE ($M)")
print(f"comps     {fm['corr']:6.3f}   {fm['mae']:6.2f}")
print(f"baseline  {r_(pb, y):6.3f}   {mae(pb):6.2f}")
print(f"baseline MAE - comps MAE: {mae(pb) - fm['mae']:+.2f}  (95% CI {lo:+.2f} to {hi:+.2f})")
print(f"{RECENT}+ signings (n={recent.sum()}): comps corr {fm['corr_recent']:.3f}, MAE {fm['mae_recent']:.2f}; "
      f"baseline MAE {mae(pb, recent):.2f}")
print(f"actual AAV inside the comps range: {fm['cover']:.0%} overall, {fm['cover_recent']:.0%} for {RECENT}+")

if n < MIN_N:
    verdict = "NO VERDICT"
    print(f"\nNO VERDICT: {n} usable contracts; the test needs at least {MIN_N}.")
else:
    verdict = "PASS" if lo > 0 and fm['corr'] > r_(pb, y) else "FAIL"
    print("\n" + verdict)

FEATS_FILE.write_text(json.dumps({'features': final, 'range_pct': chosen['pair'], 'range_rule': rule}, indent=1))
ACCURACY.write_text(json.dumps(dict(
    run_date=str(dt.date.today()), verdict=verdict, n=int(n), k=K, range_pct=chosen['pair'], range_rule=rule,
    tuned_on_holdout=['feature selection', 'foreign_career rule', 'range percentiles'],
    features=final, mae=round(fm['mae'], 2), corr=round(fm['corr'], 3),
    baseline_mae=round(mae(pb), 2), mae_diff_ci=[round(lo, 2), round(hi, 2)],
    recent_from=RECENT, n_recent=int(recent.sum()), mae_recent=round(fm['mae_recent'], 2),
    corr_recent=round(fm['corr_recent'], 3), coverage=round(fm['cover'], 3),
    coverage_recent=round(fm['cover_recent'], 3)), indent=1))
