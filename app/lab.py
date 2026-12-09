import os, json, pathlib, duckdb, numpy as np, pandas as pd, lightgbm as lgb, streamlit as st
import plotly.express as px, plotly.graph_objects as go

st.set_page_config(page_title="PitchLab", layout="wide", page_icon="⚾")
FEATS = ['velo','h_break','v_break','spin','extension',
         'velo_diff','h_diff','v_diff','same_hand']

st.markdown("<style>.block-container{padding-top:2rem;} h1{font-weight:800;letter-spacing:-1px;} [data-testid='stMetricValue']{font-size:3rem;font-weight:800;}</style>", unsafe_allow_html=True)

def model_path(season=None):
    # models/stuff_<T>.txt is trained only on seasons < T (src/train_walkforward.py).
    # Grade a season with the newest such model at or before it, so grades are
    # out-of-sample; seasons with none (the first) fall back to stuff_model.txt.
    # season=None (Sandbox) means the newest model. That is normally the model for the
    # season AFTER the last one in the data (trained on every season we have), which
    # has NO backtest until that season is played; the Sandbox says so on screen.
    ys = sorted(int(p.stem.split('_')[1]) for p in pathlib.Path("models").glob("stuff_[0-9]*.txt"))
    ok = [y for y in ys if season is None or y <= season]
    return f"models/stuff_{ok[-1]}.txt" if ok else "models/stuff_model.txt"

@st.cache_resource
def load_model(season=None):
    return lgb.Booster(model_file=model_path(season))

@st.cache_resource
def get_con():
    token = st.secrets.get("motherduck_token", os.environ.get("motherduck_token"))
    if token:
        try:
            return duckdb.connect("md:pitchlab", config={"motherduck_token": token}, read_only=True)
        except Exception as e:
            if not os.path.exists("data/pitchlab.duckdb"):
                raise  # cloud: no local copy, so surface the MotherDuck error
            print(f"MotherDuck unavailable, using local database: {e}")
    return duckdb.connect("data/pitchlab.duckdb", read_only=True)  # local fallback

@st.cache_data
def load(level):
    con = get_con()
    if level == "MLB":
        df = con.execute("SELECT game_year, pitcher, player_name, pitch_type, stand, p_throws, velo, h_break, v_break, spin, extension, delta_run_exp FROM clean WHERE delta_run_exp IS NOT NULL").df()
    else:
        # Triple-A comes from the Stats API, not Statcast: no run values, and FT is its old two-seam code
        df = con.execute("SELECT game_year, pitcher, player_name, CASE WHEN pitch_type = 'FT' THEN 'SI' ELSE pitch_type END AS pitch_type, stand, p_throws, velo, h_break, v_break, spin, extension FROM milb WHERE level = 'AAA'").df()
        # Triple-A tracking reads slightly low vs Statcast for the same pitch; put it on
        # the Statcast scale before grading (src/derive_aaa_offsets.py)
        off = json.load(open("models/aaa_offsets.json"))
        for c, v in off["add"].items():
            df[c] += v
        for c, v in off["scale"].items():
            df[c] *= v
    fb =(df[df.pitch_type.isin(['FF','SI'])]
          .groupby(['pitcher','game_year'])[['velo','h_break','v_break']]
          .mean().add_prefix('fb_').reset_index())
    df = df.merge(fb, on=['pitcher','game_year'], how='left')
    df['velo_diff'] = df.velo - df.fb_velo
    df['h_diff'] = df.h_break - df.fb_h_break
    df['v_diff'] = df.v_break - df.fb_v_break
    df['same_hand'] = (df.stand == df.p_throws).astype(int)
    df['grade'] = np.nan
    for yr in df.game_year.unique():
        i = df.game_year == yr
        df.loc[i, 'grade'] = -load_model(int(yr)).predict(df.loc[i, FEATS]) * 100
    return df

# --- Similar arsenals (descriptive only) ---
# Each pitcher-season is a vector over 8 pitch families: usage share, plus velo/HB/VB/spin
# z-scored within the family (vs MLB) and weighted by sqrt(usage). Families under 3% usage
# count as not thrown. Backtest (2022-25, n=1,259): comps' next-season results did NOT
# predict a pitcher's next season better than random same-role pitchers, so this is
# shown as a description of shape only, never as a forecast.
FAM = {'FF':'FF','SI':'SI','FC':'FC','SL':'SL','ST':'ST','SV':'ST',
       'CU':'CU','KC':'CU','CH':'CH','FS':'FS'}
FAMS = ['FF','SI','FC','SL','ST','CU','CH','FS']
SH = ['velo','h_break','v_break','spin']

def arsenal(d):
    d = d.assign(fam=d.pitch_type.map(FAM)).dropna(subset=['fam'])
    K = ['pitcher','game_year']
    pf = (d.groupby(K+['fam'])[SH].mean()
           .join(d.groupby(K+['fam']).size().rename('k')).reset_index())
    pf['use'] = pf.k / pf.groupby(K).k.transform('sum')
    return pf[pf.use >= 0.03]

def arsenal_vec(pf, stats):
    out = []
    for f in FAMS:
        g = pf[pf.fam == f].set_index(['pitcher','game_year'])
        out.append(pd.DataFrame({f'{f}_use': g.use * 2.5,
            **{f'{f}_{c}': np.sqrt(g.use) * (g[c] - stats.loc[f, (c,'mean')]) / stats.loc[f, (c,'std')]
               for c in SH}}))
    return pd.concat(out, axis=1).fillna(0.0)

def mix_label(pf):
    return (pf.sort_values('use', ascending=False)
              .groupby(['pitcher','game_year'])
              .apply(lambda g: " · ".join(f"{f} {u:.0%}" for f, u in zip(g.fam, g.use)), include_groups=False))

@st.cache_data
def comp_pool():
    m = load("MLB")
    pf = arsenal(m)
    stats = pf.groupby('fam')[SH].agg(['mean','std'])
    info = m.groupby(['pitcher','game_year']).agg(name=('player_name','first'),
                                                  grade=('grade','mean'), n=('grade','size'))
    info = info[info.n >= 500]
    V = arsenal_vec(pf, stats).loc[info.index]
    info['mix'] = mix_label(pf).reindex(info.index)
    return V, stats, info

NAMES = {'FF':'4-Seam','SI':'Sinker','FC':'Cutter','SL':'Slider','ST':'Sweeper',
         'CU':'Curveball','KC':'Knuckle Curve','CH':'Changeup','FS':'Splitter','SV':'Slurve'}

st.title("⚾ PitchLab")
level = st.radio("Level", ["MLB", "Triple-A"], horizontal=True, label_visibility="collapsed")

# always scale to MLB, so a 100 in Triple-A means MLB-average stuff
mlb = load("MLB")
@st.cache_data
def scale():
    # One fixed scale for every season (no per-season re-centering, so trends are real):
    # 100 = average MLB pitch 2021-26; 10 points = one SD of pitcher x pitch-type x season
    # averages (MLB, 200+ pitches), which is the level the app displays.
    m = load("MLB")
    g = m.groupby(['pitcher','game_year','pitch_type']).grade.agg(['mean','size'])
    return m.grade.mean(), g.loc[g['size'] >= 200, 'mean'].std()
mu, sd = scale()
df = load(level).copy()
df['stuff'] = 100 + 10 * (df.grade - mu) / sd

arse = (df.groupby(['player_name','game_year','pitch_type'])
          .agg(stuff=('stuff','mean'), velo=('velo','mean'),
               h_break=('h_break','mean'), v_break=('v_break','mean'),
               spin=('spin','mean'), n=('stuff','size')).reset_index())
arse['pct'] = (arse.groupby(['game_year','pitch_type']).stuff.rank(pct=True)*100).round(0)
arse['pitch'] = arse.pitch_type.map(NAMES).fillna(arse.pitch_type)
if level == "Triple-A":
    # ~23% of Triple-A slurves fall outside the MLB training distribution
    arse.loc[arse.pitch_type == 'SV', 'pitch'] = "Slurve ⚠️"

def style(d, cols):
    return d.style.background_gradient(cmap='RdYlGn', subset=cols).format(precision=1)

st.caption("Stuff grades from pitch shape only — no location, no results. 100 = average MLB pitch (2021–26); 110 = one SD above, among pitchers' pitch types with 200+ pitches in a season. The scale is fixed across seasons, so year-to-year changes are real. Backtested on unseen seasons: predicts next-year run prevention at **0.310** vs **0.251** for actual results."
           + (" Triple-A pitches are graded by the same MLB-trained model on the MLB scale, with Triple-A tracking adjusted to match Statcast readings (shapes shown are adjusted)."
              " **Slurve ⚠️ grades are unreliable:** about 23% of Triple-A slurves are unlike any MLB pitch the model learned from." if level == "Triple-A" else ""))

tab1, tab2, tab3, tab4 = st.tabs(["🏆  Leaderboard", "👤  Pitcher", "🎛  Sandbox", "💬  Ask"])

with tab1:
    c1, c2, c3 = st.columns([1,1,2])
    yr = c1.selectbox("Season", sorted(df.game_year.unique(), reverse=True))
    pt = c2.selectbox("Pitch", ["All"] + sorted(arse.pitch.unique()))
    mn = c3.slider("Minimum pitches thrown", 50, 1500, 200, 50)
    d = arse[(arse.game_year == yr) & (arse.n >= mn)]
    if pt != "All":
        d = d[d.pitch == pt]
    d = (d.sort_values("stuff", ascending=False).head(40)
          [['player_name','pitch','stuff','pct','velo','h_break','v_break','spin','n']]
          .rename(columns={'player_name':'Pitcher','pitch':'Pitch','stuff':'Stuff',
                           'pct':'Pctile','velo':'Velo','h_break':'HB','v_break':'VB',
                           'spin':'Spin','n':'#'}))
    st.dataframe(style(d, ['Stuff','Pctile']), width='stretch', hide_index=True, height=600)

with tab2:
    who = st.selectbox("Pitcher", sorted(df.player_name.unique()))
    p = arse[arse.player_name == who]
    sel = st.radio("Season", sorted(p.game_year.unique(), reverse=True), horizontal=True)
    py = p[p.game_year == sel].sort_values("n", ascending=False)

    c1, c2, c3 = st.columns(3)
    c1.metric("Overall Stuff", f"{np.average(py.stuff, weights=py.n):.0f}")
    c2.metric("Pitches", f"{int(py.n.sum()):,}")
    c3.metric("Best pitch", py.sort_values('stuff').iloc[-1].pitch)

    st.dataframe(style(py[['pitch','stuff','pct','velo','h_break','v_break','spin','n']]
                 .rename(columns={'pitch':'Pitch','stuff':'Stuff','pct':'Pctile','velo':'Velo',
                                  'h_break':'HB','v_break':'VB','spin':'Spin','n':'#'}),
                 ['Stuff','Pctile']), width='stretch', hide_index=True)

    c1, c2 = st.columns(2)
    lg = arse[(arse.game_year == sel) & (arse.n >= 100)]
    fig = px.scatter(lg, x="h_break", y="v_break", opacity=0.12,
                     color_discrete_sequence=['#bbb'],
                     labels={'h_break':'Horizontal break (in)','v_break':'Vertical break (in)'})
    fig.add_trace(go.Scatter(x=py.h_break, y=py.v_break, mode='markers+text',
                             text=py.pitch, textposition='top center',
                             marker=dict(size=py.n/py.n.max()*40+12, color=py.stuff,
                                         colorscale='RdYlGn', line=dict(width=2, color='white'))))
    fig.update_layout(title="Movement vs the league", showlegend=False, height=460)
    c1.plotly_chart(fig, width='stretch')

    tr = p.groupby("game_year").apply(lambda x: np.average(x.stuff, weights=x.n)).reset_index(name="Stuff")
    f2 = px.line(tr, x="game_year", y="Stuff", markers=True)
    f2.add_hline(y=100, line_dash="dash", line_color="gray")
    f2.update_traces(line_color='#e34', line_width=3, marker_size=10)
    f2.update_layout(title="Stuff by season", height=460, xaxis_title="")
    c2.plotly_chart(f2, width='stretch')

    st.subheader("Similar arsenals — descriptive, not predictive")
    st.caption("These pitchers throw similar shapes; this does not forecast performance. "
               "Most similar first, from MLB pitcher-seasons with 500+ pitches, 2021–2026 "
               "(one row per pitcher, his closest season; the pitcher's own seasons are excluded).")
    V, stats, info = comp_pool()
    me = df[(df.player_name == who) & (df.game_year == sel)]
    me_pf = arsenal(me.assign(pitcher=0))   # one combined arsenal for this name + season
    if me_pf.empty:
        st.info("Not enough pitches to describe this arsenal.")
    else:
        x = arsenal_vec(me_pf, stats).reindex(columns=V.columns, fill_value=0.0).values[0]
        dist = np.sqrt(((V.values - x) ** 2).sum(axis=1))
        pid = info.index.get_level_values('pitcher')
        dist[pid.isin(me.pitcher.unique())] = np.inf
        # one row per pitcher: his closest season
        ranked = pd.Series(dist, index=pid).sort_values()
        ranked = ranked[np.isfinite(ranked.values)]
        first = ~ranked.index.duplicated()
        top = [int(np.flatnonzero((pid == p) & (dist == d))[0])
               for p, d in ranked[first].head(10).items()]
        comps = info.iloc[top].reset_index()
        comps['Overall Stuff'] = 100 + 10 * (comps.grade - mu) / sd
        st.write(f"**{who}, {sel}:** {mix_label(me_pf).iloc[0]}")
        st.dataframe(comps[['name','game_year','mix','Overall Stuff']]
                     .rename(columns={'name':'Pitcher','game_year':'Season','mix':'Pitch mix'}),
                     width='stretch', hide_index=True,
                     column_config={'Season': st.column_config.NumberColumn(format="%d"),
                                    'Overall Stuff': st.column_config.NumberColumn(format="%.0f")})

with tab3:
    st.subheader("Design a pitch")
    sb_year = int(pathlib.Path(model_path()).stem.split('_')[1]) if model_path() != "models/stuff_model.txt" else None
    last_year = int(mlb.game_year.max())
    if sb_year and sb_year > last_year:
        st.caption(f"Graded by the {sb_year} model, trained on {int(mlb.game_year.min())}–{last_year}. "
                   f"**It has no backtest yet:** there's no {sb_year} data to grade it against. "
                   f"The backtest in the header covers the earlier per-season models.")
    c1, c2, c3 = st.columns([1,1,1.2])
    velo = c1.slider("Velocity (mph)", 65.0, 105.0, 94.0, 0.5)
    spin = c1.slider("Spin (rpm)", 1000, 3200, 2300, 25)
    ext  = c1.slider("Extension (ft)", 4.5, 8.0, 6.5, 0.1)
    hb   = c2.slider("Horizontal break (in) — + is arm side", -25.0, 25.0, 8.0, 0.5)
    vb   = c2.slider("Vertical break (in) — + is ride", -20.0, 25.0, 15.0, 0.5)
    same = c2.checkbox("Same-handed batter", value=True)
    c1.markdown("**Your fastball**")
    fbv  = c1.slider("Fastball velocity (mph)", 80.0, 105.0, 94.0, 0.5)
    fbhb = c1.slider("Fastball horizontal break (in)", -25.0, 25.0, 8.0, 0.5)
    fbvb = c1.slider("Fastball vertical break (in)", -20.0, 25.0, 15.0, 0.5)

    row = pd.DataFrame([{'velo':velo,'h_break':hb,'v_break':vb,'spin':spin,'extension':ext,
        'velo_diff':velo-fbv,'h_diff':hb-fbhb,'v_diff':vb-fbvb,'same_hand':int(same)}])[FEATS]
    s = 100 + 10 * ((-load_model().predict(row)[0]*100) - mu) / sd

    with c3:
        st.metric("Stuff grade", f"{s:.0f}")
        st.progress(float(min(max((s-70)/60, 0), 1.0)))
        st.write("**" + ("Elite" if s>=115 else "Above average" if s>=105
                 else "Average" if s>=95 else "Below average") + "**")

    real = df[(df.velo.between(velo-1.5, velo+1.5)) & (df.h_break.between(hb-2, hb+2)) &
              (df.v_break.between(vb-2, vb+2))]
    if len(real) < 200:
        st.warning(f"⚠️ Very few real {level} pitches look like this. The grade is an extrapolation.")
    else:
        st.success(f"Based on {len(real):,} similar real {level} pitches.")
        top = (real.groupby(['player_name','pitch_type']).size()
                   .reset_index(name='Pitches').sort_values('Pitches', ascending=False).head(10))
        top['pitch_type'] = top.pitch_type.map(NAMES).fillna(top.pitch_type)
        top.columns = ['Pitcher','Pitch','Pitches']
        st.write("**Who throws something like this:**")
        st.dataframe(top, width='stretch', hide_index=True)


with tab4:
    st.subheader("Ask the data anything")
    st.caption("Your question becomes a database query. The SQL is shown so you can check it.")
    st.write("Try: *Which pitchers threw the hardest average sweeper in 2026?*")
    q = st.text_input("Question", key="askbox")
    if q:
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path.cwd() / "src"))
        from dotenv import load_dotenv
        load_dotenv()
        try:
            from ask import ask as run_ask
            with st.spinner("Thinking..."):
                sql, res, summary = run_ask(q)
            if summary:
                st.success(summary)
            st.dataframe(res, width='stretch', hide_index=True)
            with st.expander("SQL used"):
                st.code(sql, language="sql")
        except Exception as e:
            st.error(f"Could not answer that: {e}")
