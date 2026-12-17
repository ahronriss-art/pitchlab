"""Fair-AAV range for a pre-arb pitcher extension, from comparable signed deals.

    uv run python src/value_contract.py "Troy Melton" --service 1.068 --years 6
    uv run python src/value_contract.py --id 675512 --service 1.068 --years 5 6 7 --as-of 2026-11-19

--service is MLB service time in years.days text (1.068 = 1 year, 68 days); the
Stats API does not publish it. --years is the contract length to price (it is a
matching feature, so each length gets its own comps and range).

Everything about the pitcher is as of the day before --as-of (default: today):
K-BB%, innings, role from his Stats API game logs; foreign_career from his
affiliated-ball record (override with --foreign yes/no).

The range is a percentile pair of the comps' AAVs (moved to the target year by
MLB average salary growth), chosen by the holdout test to cover ~80% of actual deals. Accuracy is read from the last holdout run of
test_contract_comps.py, not hard-coded.
"""
import argparse, datetime as dt, json, re, sys, warnings
import duckdb, numpy as np, pandas as pd
import statsapi as S
from comps import K, range_pct, ACCURACY, deflator, salary_index, load_pool, features, match, summarize

warnings.simplefilter('ignore', FutureWarning)
ap = argparse.ArgumentParser()
ap.add_argument('name', nargs='?')
ap.add_argument('--id', type=int)
ap.add_argument('--service', required=True, help='years.days text, e.g. 1.068')
ap.add_argument('--years', type=int, nargs='+', required=True)
ap.add_argument('--as-of', default=str(dt.date.today()))
ap.add_argument('--first-season', type=int, help='first season the deal covers (for age)')
ap.add_argument('--foreign', choices=['auto', 'yes', 'no'], default='auto')
a = ap.parse_args()

if not re.fullmatch(r"\d+\.\d{3}", a.service) or int(a.service.split('.')[1]) >= 172:
    sys.exit(f"--service must be years.days text with days < 172, e.g. 1.068 (got {a.service!r})")
service_years = int(a.service.split('.')[0]) + int(a.service.split('.')[1]) / 172
as_of = dt.date.fromisoformat(a.as_of)

# ---- who ---------------------------------------------------------------------
if a.id:
    pid = a.id
elif a.name:
    hits = [p for p in S.search(a.name)
            if p.get('primaryPosition', {}).get('type') in ('Pitcher', 'Two-Way Player')]
    if len(hits) != 1:
        print(f"'{a.name}' matched {len(hits)} pitchers; pass --id:")
        for p in hits:
            print(f"  {p['id']}  {p['fullName']}  born {p.get('birthDate')}  debut {p.get('mlbDebutDate')}")
        sys.exit(1)
    pid = hits[0]['id']
else:
    sys.exit("give a player name or --id")
p = S.person(pid)
name, bd = p['fullName'], p.get('birthDate')
debut = dt.date.fromisoformat(p['mlbDebutDate']) if p.get('mlbDebutDate') else None
if debut is None or debut >= as_of:
    sys.exit(f"{name} has no MLB games before {as_of}; nothing to match on.")

first = a.first_season or (as_of.year if as_of.month <= 4 else as_of.year + 1)
b = dt.date.fromisoformat(bd)
age = first - b.year - ((7, 1) < (b.month, b.day))           # Cot's convention: age on July 1 of first season
cs = S.counting(pid, debut, as_of)
fc, fc_why = S.foreign_career(pid, bd, debut, as_of)
if a.foreign != 'auto':
    fc, fc_why = a.foreign == 'yes', 'set by --foreign'

# ---- pool ----------------------------------------------------------------------
con = duckdb.connect("data/pitchlab.duckdb", read_only=True)
pool = load_pool(con)
pool = pool[pool.flag.isna()]
own = pool[pool.mlbam_id == pid]
pool = pool[pool.mlbam_id != pid]                              # never use his own deal as a comp
pool = pool[pool.signing_date.dt.date < as_of]                 # only deals signed before as_of
feats = features()
pct = range_pct()
pct_txt = ('lowest to highest of the comps' if tuple(pct) == (0, 100)
           else f"{pct[0]:g}th-{pct[1]:g}th percentile of the comps")
acc = json.loads(ACCURACY.read_text()) if ACCURACY.exists() else None
idx = deflator()
lvl, lvl_note = salary_index(idx, as_of.year)

warn = []
if len(own):
    warn.append(f"{name}'s own deal(s) are in the contract table and were left out of the comps: " +
                "; ".join(f"{r.signing_date:%Y-%m-%d} {r.years}y ${r.total_guarantee_m:.1f}M (AAV ${r.aav_m:.2f}M)"
                          for r in own.itertuples()))
if cs['ip'] < 40:
    warn.append(f"only {cs['ip']} MLB IP before {as_of}; the test excluded contracts under 40 IP")
if service_years >= 3:
    warn.append("3+ years of service: arbitration-eligible, outside the pre-arb pool")
if lvl_note:
    warn.append(lvl_note)
if acc is None:
    warn.append("no holdout results found; run src/test_contract_comps.py")
elif acc['features'] != feats:
    warn.append("feature set differs from the last holdout run; rerun src/test_contract_comps.py")
elif acc['verdict'] != 'PASS':
    warn.append(f"last holdout verdict was {acc['verdict']}; do not rely on this range")
for y in a.years:
    if not pool.years.min() <= y <= pool.years.max():
        warn.append(f"{y}-year deal is outside the pool's range ({pool.years.min()}-{pool.years.max()} years)")

pd.set_option('display.width', 250)
m = lambda x: f"${x:.2f}M"
print(f"\n{name} ({pid})  as of {as_of}  [everything from games before this date]")
print(f"  matched on: age {age} (July 1, {first}), service {a.service} ({service_years:.2f} yrs), "
      f"{cs['role']} ({cs['starts']} GS / {cs['games']} G), K-BB% {cs['k_bb_pct']:.1f}, "
      f"{cs['ip']} IP ({cs['pa']} BF), foreign career: {'yes - ' + fc_why if fc else 'no'}")
print(f"  features: {', '.join(feats)}")

target = dict(age_at_signing=age, service_years=service_years, is_sp=float(cs['role'] == 'SP'),
              k_bb_pct=cs['k_bb_pct'], ip=cs['ip'], is_foreign=float(fc))
for yrs in a.years:
    target['years'] = yrs
    c = match(pool, target, feats, as_of.year, K, idx)
    s = summarize(c)
    print(f"\n=== {yrs}-year deal ===")
    print(f"  FAIR AAV RANGE: {m(s['low'])} - {m(s['high'])}   "
          f"({pct_txt}, {as_of.year} dollars; median {m(s['median'])})")
    if acc:
        print(f"  this range caught the actual AAV in {acc['coverage']:.0%} of held-out deals "
              f"({acc['coverage_recent']:.0%} for {acc['recent_from']}+)")
    print(f"  total guarantee: ${s['low'] * yrs:.1f}M - ${s['high'] * yrs:.1f}M over {yrs} years")
    t = c.assign(signed=c.signing_date.dt.strftime('%Y-%m-%d'),
                 kbb=c.k_bb_pct.round(1), dist=c.distance.round(2),
                 foreign=np.where(c.foreign_career, 'yes', ''),
                 total=c.total_guarantee_m.map(lambda v: f"${v:.1f}M"),
                 aav=c.aav_m.map(m), aav_adj=c.adj_aav_m.map(m),
                 options=c.club_options.fillna(''))
    print(f"  {len(c)} comps, nearest first (AAV in {as_of.year}$ = AAV x salary growth since signing):")
    print('    ' + t[['dist', 'player_name', 'club', 'signed', 'age_at_signing', 'service_time', 'role', 'kbb', 'ip',
             'foreign', 'years', 'total', 'aav', 'aav_adj', 'options']]
          .rename(columns={'player_name': 'comp', 'age_at_signing': 'age', 'service_time': 'svc',
                           'kbb': 'K-BB%', 'aav_adj': f'AAV {as_of.year}$'})
          .to_string(index=False).replace('\n', '\n    '))

if acc:
    print(f"\nACCURACY (holdout test {acc['run_date']}, {acc['n']} signed deals, each predicted from the others):")
    print(f"  average error ${acc['mae']:.2f}M per year of AAV (corr {acc['corr']:.2f}); "
          f"weaker on {acc['recent_from']}+ deals: ${acc['mae_recent']:.2f}M (n={acc['n_recent']}).")
    print(f"  range = {pct_txt}, picked as the narrowest that caught >= 80%: "
          f"it caught {acc['coverage']:.0%} of actual AAVs ({acc['coverage_recent']:.0%} for {acc['recent_from']}+).")
    t = acc['tuned_on_holdout']
    print(f"  CAVEAT: the {', the '.join(t[:-1])} and the {t[-1]} were all chosen on these same {acc['n']} deals,")
    print(f"  so the error and coverage above are optimistic; expect somewhat larger misses and lower")
    print(f"  coverage on new deals. No untouched test set exists yet.")
for w in warn:
    print(f"WARNING: {w}")
