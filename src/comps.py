"""Comparable-contract matching, shared by test_contract_comps.py and value_contract.py.

A target is matched to the k nearest signed contracts by Euclidean distance on
z-scored features (scaled on the pool, never on the target). Each comp's AAV is
moved to the target's year with MLB average salary growth (contracts/inflation.csv).

The range is a pair of percentiles of the k comps' adjusted AAVs, so it widens
when the comps disagree. The pair is FIXED_PCT (2.5-97.5, chosen by the user
from the holdout calibration table: 78% coverage vs 82% for the comps' full spread,
but narrower); with FIXED_PCT = None the test picks the narrowest symmetric pair
covering >= TARGET_COVERAGE. Stored with the features in contracts/comps_features.json. Real coverage is in comps_accuracy.json.
"""
import json, pathlib
import numpy as np, pandas as pd

K = 10
DEFAULT_PCT = (10, 90)
TARGET_COVERAGE = 0.80
FIXED_PCT = (2.5, 97.5)
BASE_FEATS = ['age_at_signing', 'service_years', 'is_sp', 'k_bb_pct', 'ip']
CANDIDATE_FEATS = ['years', 'is_foreign']
ACCURACY = pathlib.Path("contracts/comps_accuracy.json")
FEATS_FILE = pathlib.Path("contracts/comps_features.json")


def deflator():
    return pd.read_csv("contracts/inflation.csv").set_index('year').mlb_avg_salary


def salary_index(idx, year):
    """Salary level for a year; past the last row, use the last row (and say so)."""
    if year in idx.index:
        return idx[year], None
    last = idx.index.max()
    return idx[last], f"no {year} salary figure yet; using {last}"


def load_pool(con):
    d = con.execute("""
    SELECT c.player_name, c.mlbam_id, c.signing_date, c.age_at_signing, c.service_time,
           c.service_years, c.years, c.total_guarantee_m, c.aav_m, c.club_options, c.club,
           s.role, s.k_bb_pct, s.ip, s.games, s.starts, s.foreign_career, s.foreign_reason, s.flag
    FROM contracts c JOIN contract_snapshots s USING (mlbam_id, signing_date)
    """).df()
    d['signing_date'] = pd.to_datetime(d.signing_date)
    d['year'] = d.signing_date.dt.year
    d['is_sp'] = (d.role == 'SP').astype(float)
    d['is_foreign'] = d.foreign_career.astype(float)
    d['bucket'] = d.service_years.clip(upper=2.999).astype(int)
    return d


def features():
    """Feature list chosen by the last holdout test run."""
    if FEATS_FILE.exists():
        return json.loads(FEATS_FILE.read_text())['features']
    return BASE_FEATS


def range_pct():
    """Percentile pair chosen by the last holdout test run."""
    if FEATS_FILE.exists():
        return tuple(json.loads(FEATS_FILE.read_text()).get('range_pct', DEFAULT_PCT))
    return DEFAULT_PCT


def match(pool, target, feats, target_year, k=K, idx=None):
    """Return the k nearest contracts in `pool` to `target` (dict/Series of feats),
    with distance and AAV adjusted to target_year."""
    idx = deflator() if idx is None else idx
    lvl, _ = salary_index(idx, target_year)
    o = pool.copy()
    o['adj_aav_m'] = o.aav_m * lvl / o.year.map(lambda y: salary_index(idx, y)[0])
    mu, sd = o[feats].mean(), o[feats].std().replace(0, 1).fillna(1)
    z = (o[feats] - mu) / sd
    zi = (pd.Series({f: target[f] for f in feats}, dtype=float) - mu) / sd
    o['distance'] = np.sqrt(((z - zi) ** 2).sum(axis=1))
    return o.nsmallest(min(k, len(o)), 'distance')


def summarize(comps, pct=None):
    a = comps.adj_aav_m
    lo, hi = np.percentile(a, pct or range_pct())
    return dict(low=lo, high=hi, median=a.median(), mean=a.mean())
