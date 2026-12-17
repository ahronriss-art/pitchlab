"""Load contracts/contracts.csv (filled in by hand) into the `contracts` table.

One row per pre-arbitration pitcher extension. Money is in $ millions.
service_time uses MLB's years.days format (172 days = 1 year): 1.012 = 1 year, 12 days.
Also fetches each pitcher's MLB debut date from the Stats API (cached in
contracts/people.json) so snapshots can tell whether the data covers his career.
"""
import json, pathlib, urllib.request
import duckdb, pandas as pd

CSV = "contracts/contracts.csv"
CACHE = pathlib.Path("contracts/people.json")
REQ = ['player_name', 'mlbam_id', 'signing_date', 'age_at_signing', 'service_time',
       'years', 'total_guarantee_m', 'aav_m', 'club_options']

# service_time must stay text: read as float, "1.170" would become 1.17 (= 1 yr 17 days)
df = pd.read_csv(CSV, dtype={'service_time': str, 'club_options': str, 'notes': str})
missing = [c for c in REQ if c not in df.columns]
assert not missing, f"missing columns: {missing}"
df['signing_date'] = pd.to_datetime(df.signing_date).dt.date
df = df.dropna(subset=['mlbam_id', 'signing_date', 'aav_m'])
df['mlbam_id'] = df.mlbam_id.astype(int)
assert not df.duplicated(['mlbam_id', 'signing_date']).any(), "duplicate contract rows"

# service time "1.012" -> 1 + 12/172 years. Must be exactly years.DDD text.
df['service_time'] = df.service_time.str.strip()
bad_st = ~df.service_time.str.fullmatch(r"\d+\.\d{3}")
assert not bad_st.any(), f"service_time not in years.DDD text form: {df.loc[bad_st, ['player_name', 'service_time']].values.tolist()}"
days = df.service_time.str.split('.').str[1].astype(int)
assert (days < 172).all(), f"service_time days >= 172: {df.loc[days >= 172, 'player_name'].tolist()}"
df['service_years'] = df.service_time.str.split('.').str[0].astype(int) + days / 172

# AAV sanity check against total / years
bad = (df.aav_m - df.total_guarantee_m / df.years).abs() > 0.05
if bad.any():
    print("WARNING: aav_m != total_guarantee_m / years for:", df.loc[bad, 'player_name'].tolist())

cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
for pid in df.mlbam_id:
    if str(pid) not in cache:
        with urllib.request.urlopen(f"https://statsapi.mlb.com/api/v1/people/{pid}", timeout=20) as r:
            p = json.load(r)['people'][0]
        cache[str(pid)] = {'name': p['fullName'], 'birth_date': p.get('birthDate'),
                           'mlb_debut': p.get('mlbDebutDate')}
CACHE.write_text(json.dumps(cache, indent=1))
df['mlb_debut'] = pd.to_datetime(df.mlbam_id.map(lambda i: cache[str(i)]['mlb_debut'])).dt.date
df['api_name'] = df.mlbam_id.map(lambda i: cache[str(i)]['name'])
mism = df[df.api_name.str.lower() != df.player_name.str.lower()]
if len(mism):
    print("WARNING: name in CSV doesn't match MLBAM id:\n", mism[['player_name', 'mlbam_id', 'api_name']])

con = duckdb.connect("data/pitchlab.duckdb")
con.register('df', df.drop(columns='api_name'))
con.execute("CREATE OR REPLACE TABLE contracts AS SELECT * FROM df")
print(con.execute("SELECT player_name, signing_date, service_years, aav_m, mlb_debut FROM contracts ORDER BY signing_date").df())
