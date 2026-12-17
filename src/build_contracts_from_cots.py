"""Build contracts/contracts.csv from the raw Cot's Baseball Contracts extensions sheet.

Source: contracts/cots_extensions_2000_27.csv (Cot's "MLB-Extensions 2000-27", by date).
Keeps pitchers (Pos contains "hp") with MLS < 3.000, signed 2012-2026.

- service_time stays the exact MLS text from Cot's (years.days, 172-day year):
  "1.170" is 1 year 170 days. It is never parsed as a float here.
- Known Cot's typo: "Ashby, Andy" (2022-07-23, MIL) is Aaron Ashby.
- cots_role: SP if Cot's Pos has the "-s" starter suffix (rhp-s / lhp-s), else RP.
- mlbam_id: resolved by name with the Stats API people search. A match is accepted
  only if exactly one candidate is a pitcher who debuted before the signing date
  and whose age fits Cot's age (within 1 year). Anything else is printed as
  UNRESOLVED and the script exits without writing, rather than guessing.
  Manual IDs (verified separately) go in MANUAL_IDS.
"""
import csv, datetime as dt, json, re, sys, unicodedata, urllib.parse, urllib.request
import pandas as pd

RAW = "contracts/cots_extensions_2000_27.csv"
OUT = "contracts/contracts.csv"
NAME_FIXES = {("Ashby, Andy", "2022-07-23"): "Ashby, Aaron"}
# (cots_name, date) -> mlbam_id, for names the search can't resolve
MANUAL_IDS = {
    # Stats API name is "Jonathon Niese": LHP, NYM debut 2008-09-02, born 1986-10-27 (25 at signing)
    ("Niese, Jon", "2012-04-04"): 477003,
}

rows = list(csv.reader(open(RAW, encoding="utf-8")))
hdr = rows[3]
d = pd.DataFrame(rows[4:], columns=hdr).astype(str)
d['date'] = pd.to_datetime(d.Date.str.strip().str.replace(' ', '-'), errors='coerce')
assert d.date.notna().all(), d[d.date.isna()][['Player', 'Date']]
assert d.MLS.str.fullmatch(r"\d+\.\d{3}").all(), d[~d.MLS.str.fullmatch(r"\d+\.\d{3}")][['Player', 'MLS']]
d = d[d.Pos.str.contains('hp') & d.date.dt.year.between(2012, 2026)
      & (d.MLS.str.split('.').str[0].astype(int) < 3)].copy()
print(f"{len(d)} pitcher extensions with MLS < 3.000, 2012-2026")

money = lambda s: float(re.sub(r"[$,\s]", "", s)) / 1e6
fold = lambda s: unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()

def search(name):
    url = "https://statsapi.mlb.com/api/v1/people/search?" + urllib.parse.urlencode({'names': name})
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r).get('people', [])

out, unresolved = [], []
for r in d.itertuples():
    date = r.date.date()
    cots = r.Player.strip()
    name = NAME_FIXES.get((cots, str(date)), cots)
    last, first = [x.strip() for x in name.split(',', 1)]
    full = f"{first} {last}"
    notes = []
    if name != cots:
        notes.append(f"Cot's lists '{cots}'; corrected to {full}")
    if (cots, str(date)) in MANUAL_IDS:
        pid, api_name = MANUAL_IDS[(cots, str(date))], full
        notes.append('mlbam_id set by hand (name search found no match)')
    else:
        cands = {p['id']: p for q in {full, fold(full)} for p in search(q)}.values()
        ok = []
        for p in cands:
            if p.get('primaryPosition', {}).get('type') not in ('Pitcher', 'Two-Way Player'):
                continue
            if fold(p.get('lastName', '')) != fold(last):
                continue
            deb, bd = p.get('mlbDebutDate'), p.get('birthDate')
            if not deb or dt.date.fromisoformat(deb) >= date:
                continue
            if bd:
                b = dt.date.fromisoformat(bd)
                age = date.year - b.year - ((date.month, date.day) < (b.month, b.day))
                season_age = date.year - b.year - ((7, 1) < (b.month, b.day))
                if min(abs(age - int(r.Age)), abs(season_age - int(r.Age))) > 1:
                    continue
            ok.append(p)
        if len(ok) != 1:
            unresolved.append((cots, str(date), r.Club, r.Age,
                               [(p['id'], p['fullName'], p.get('birthDate'), p.get('mlbDebutDate')) for p in cands]))
            continue
        pid, api_name = ok[0]['id'], ok[0]['fullName']
    opt = r.Option.strip()
    out.append(dict(player_name=api_name, mlbam_id=pid, signing_date=str(date),
                    age_at_signing=int(r.Age), service_time=r.MLS.strip(),
                    years=int(r.Years), total_guarantee_m=round(money(r.Guarantee), 4),
                    aav_m=round(money(r.AAV), 4), club_options=opt or None,
                    cots_role='SP' if r.Pos.endswith('-s') else 'RP', club=r.Club.strip(),
                    notes="; ".join(notes) or None))

if unresolved:
    print("\nUNRESOLVED (not written):")
    for u in unresolved:
        print(" ", u[:4], "\n    candidates:", u[4])
    sys.exit(1)

o = pd.DataFrame(out).sort_values('signing_date')
o.to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(o)} rows")
print(o[['player_name', 'mlbam_id', 'signing_date', 'service_time', 'aav_m', 'cots_role']].to_string(index=False))
