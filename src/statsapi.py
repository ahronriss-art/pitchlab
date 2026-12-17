"""MLB Stats API helpers shared by contract_snapshots.py and value_contract.py.

Everything here is computed as of a cutoff date, using only games strictly
before it. Completed seasons are cached on disk; the current season is not.
"""
import datetime as dt, json, pathlib, urllib.parse, urllib.request
import pandas as pd

CACHE = pathlib.Path("data/statsapi_gamelogs")
LEVELS = [1, 11, 12, 13, 14, 15, 16]   # MLB, AAA, AA, A+, A, short-season A, rookie


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def _cached(name, season, url):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / name
    if f.exists():
        return json.loads(f.read_text())
    st = _get(url)['stats']
    splits = st[0]['splits'] if st else []
    if season < dt.date.today().year:
        f.write_text(json.dumps(splits))
    return splits


def person(pid):
    return _get(f"https://statsapi.mlb.com/api/v1/people/{pid}")['people'][0]


def search(name):
    url = "https://statsapi.mlb.com/api/v1/people/search?" + urllib.parse.urlencode({'names': name})
    return _get(url).get('people', [])


def gamelog(pid, season):
    """One row per regular-season MLB game pitched."""
    splits = _cached(f"{pid}_{season}.json", season,
                     f"https://statsapi.mlb.com/api/v1/people/{pid}/stats"
                     f"?stats=gameLog&group=pitching&season={season}&gameType=R")
    return pd.DataFrame([dict(date=dt.date.fromisoformat(x['date']), bf=x['stat']['battersFaced'],
                              k=x['stat']['strikeOuts'], bb=x['stat']['baseOnBalls'],
                              outs=x['stat']['outs'], gs=x['stat']['gamesStarted'])
                         for x in splits], columns=['date', 'bf', 'k', 'bb', 'outs', 'gs'])


def counting(pid, debut, cutoff):
    """MLB career pitching before `cutoff`: pa, k_bb_pct, ip, games, starts, role."""
    has = debut is not None and not pd.isna(debut) and debut < cutoff
    gl = (pd.concat([gamelog(pid, y) for y in range(debut.year, cutoff.year + 1)]) if has
          else gamelog(pid, cutoff.year).iloc[:0])
    gl = gl[gl.date < cutoff]
    pa, k, bb, outs = int(gl.bf.sum()), gl.k.sum(), gl.bb.sum(), gl.outs.sum()
    games, starts = len(gl), int(gl.gs.sum())
    return dict(pa=pa, k_bb_pct=(k - bb) / pa * 100 if pa else float('nan'),
                ip=round(outs / 3, 1), games=games, starts=starts,
                role=('SP' if starts >= games / 2 else 'RP') if games else None)


def _splits(pid, sp):
    return _cached(f"{pid}_yby_{sp}.json", 0,      # 0: always cached; delete to refresh
                   f"https://statsapi.mlb.com/api/v1/people/{pid}/stats"
                   f"?stats=yearByYear&group=pitching&sportId={sp}")


_ORG = {}
def _org(team_id, season):
    """MLB parent organization id of an MLB or MiLB team in that season
    (affiliations change, so the current parent is not good enough)."""
    if (team_id, season) not in _ORG:
        t = _get(f"https://statsapi.mlb.com/api/v1/teams/{team_id}?season={season}")['teams'][0]
        _ORG[(team_id, season)] = t.get('parentOrgId') or t['id']
    return _ORG[(team_id, season)]


def affiliated_seasons(pid, cutoff):
    """{season: set of MLB org ids} for affiliated (MLB/MiLB) pitching through cutoff.year."""
    out = {}
    for sp in LEVELS:
        for x in _splits(pid, sp):
            y = int(x['season'])
            if y <= cutoff.year and x.get('team', {}).get('id'):
                out.setdefault(y, set()).add(x['team']['id'])
    return out


def foreign_career(pid, birth_date, debut, cutoff):
    """(flag, reason). Proxy for a pro career outside affiliated ball (NPB/KBO/CPBL),
    which the Stats API has no stats for:
      - first affiliated season at age >= 25 (e.g. an NPB veteran's MLB debut), or
      - >= 2 consecutive seasons with no affiliated pitching before the signing year,
        AND a different MLB organization on each side of the gap. (Injured players
        rehab and return in their own org; 2020 is ignored, there was no MiLB season.)
    Uses only seasons up to the signing year.
    """
    seasons = affiliated_seasons(pid, cutoff)
    if debut is not None and not pd.isna(debut) and debut < cutoff:
        seasons.setdefault(debut.year, set())
    if not seasons:
        return False, None
    ys = sorted(seasons)
    if birth_date:
        b = dt.date.fromisoformat(birth_date) if isinstance(birth_date, str) else birth_date
        age0 = ys[0] - b.year - ((7, 1) < (b.month, b.day))   # season age on July 1
        if age0 >= 25:
            return True, f"first affiliated season {ys[0]} at age {age0}"
    have = set(ys) | {2020}
    y = ys[0]
    while y < cutoff.year:
        if y in have:
            y += 1
            continue
        end = y
        while end + 1 < cutoff.year and end + 1 not in have:
            end += 1
        before = max(v for v in ys if v < y)
        after = min((v for v in ys if v > end), default=None)
        if end - y + 1 >= 2 and after is not None:
            o_before = {_org(t, before) for t in seasons[before]}
            o_after = {_org(t, after) for t in seasons[after]}
            if not (o_before & o_after):
                return True, f"no affiliated pitching {y}-{end}, then a new organization"
        y = end + 1
    return False, None
