"""
Global Situation Monitor: conflict and attack reporting, built from GDELT.

What it does
  1. Pulls 90 days of news coverage about conflict and attacks (airstrikes, shelling,
     bombings, missiles, drones, clashes, fighting) for a country watchlist from the free
     GDELT DOC 2.0 API (no account or API key needed).
  2. Measures how much of global news coverage this is (volume) and how negative it is (tone).
  3. Flags countries whose last 7 days are unusually high against their own previous 28 days.
  4. Optionally lists the latest headlines per country (--headlines).
  5. Writes one interactive HTML dashboard plus the CSV data behind it.

Run:   pip install pandas plotly requests
       python situation_monitor.py                   (resumes: only downloads missing countries)
       python situation_monitor.py --headlines       (also downloads recent headlines)
       python situation_monitor.py --refresh         (downloads everything again)
       python situation_monitor.py --only Yemen "Saudi Arabia"   (download just these)
       python situation_monitor.py --demo            (made-up data, to preview the layout)

Limits: GDELT measures MEDIA ATTENTION, not verified events. Coverage is skewed towards
international and English-language outlets. For verified event counts use ACLED.
"""
import html
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests

# ------------------------- Settings you can change -------------------------
TIMESPAN = "90d"
THEME_TERMS = "(conflict OR attack OR airstrike OR shelling OR bombing OR missile OR drone OR clashes OR fighting)"
WATCHLIST = {            # country name used in the search : ISO-3 code for the map
    "Saudi Arabia": "SAU", "Yemen": "YEM", "Iran": "IRN", "Palestine": "PSE",
    "Israel": "ISR", "Syria": "SYR", "Lebanon": "LBN", "Iraq": "IRQ",
    "Ukraine": "UKR",
}
SEARCH_TERMS = {         # override when GDELT rejects a short name or one word is not enough
    "Iran": "(Iranian OR Tehran)",
    "Iraq": "(Iraqi OR Baghdad)",
    "Palestine": '(Palestinian OR Gaza OR "West Bank")',
}
HEADLINES_PER_COUNTRY = 5
OUT = Path("monitor_output_conflict")    # new folder, so older data with other search words is untouched
API = "https://api.gdeltproject.org/api/v2/doc/doc"
PAUSE = 10               # GDELT asks for at most one request every 5 seconds; 10 is safer
# ---------------------------------------------------------------------------


def search_term(name):
    return SEARCH_TERMS.get(name) or (f'"{name}"' if " " in name else name)


def get_json(params, label):
    """One GDELT request with patient retries. Returns a dict, or None if it fails."""
    for attempt in range(5):
        try:
            r = requests.get(API, params=params, timeout=60)
            if "too short" in r.text or "too long" in r.text:
                print(f"  {label}: GDELT rejected the search term ({r.text[:60].strip()}). Skipping.")
                return None
            if r.status_code == 429 or not r.text.lstrip().startswith("{"):
                wait = 30 * (attempt + 1)              # rate limited: back off 30, 60, 90 ... s
                print(f"  {label}: GDELT said '{r.text[:70].strip()}' - waiting {wait}s")
                time.sleep(wait)
                continue
            return r.json()
        except Exception as e:                          # network hiccup
            print(f"  retry {attempt + 1} for {label}: {type(e).__name__}")
            time.sleep(PAUSE + 10 * attempt)
    return None


def fetch_timeline(name, mode):
    """Return a DataFrame(date, value) for one country and one GDELT timeline mode."""
    params = {"query": f"{search_term(name)} {THEME_TERMS}", "mode": mode,
              "format": "json", "timespan": TIMESPAN}
    data = get_json(params, f"{name} ({mode})")
    timeline = (data or {}).get("timeline") or []
    if not timeline:
        return pd.DataFrame(columns=["date", "value"])
    df = pd.DataFrame(timeline[0]["data"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%SZ", errors="coerce")
    return df[["date", "value"]].dropna()


def fetch_headlines(name):
    """Latest articles (title, link, source, date) for one country."""
    params = {"query": f"{search_term(name)} {THEME_TERMS}", "mode": "artlist", "format": "json",
              "maxrecords": HEADLINES_PER_COUNTRY, "sort": "datedesc", "timespan": "7d"}
    data = get_json(params, f"{name} (headlines)")
    rows = []
    for a in (data or {}).get("articles") or []:
        rows.append({"country": name, "title": a.get("title", ""), "url": a.get("url", ""),
                     "domain": a.get("domain", ""), "seendate": a.get("seendate", "")})
    return pd.DataFrame(rows, columns=["country", "title", "url", "domain", "seendate"])


def load_data(refresh=False):
    OUT.mkdir(exist_ok=True)
    cache = OUT / "gdelt_daily.csv"
    have = pd.DataFrame()
    if cache.exists() and not refresh:
        have = pd.read_csv(cache, parse_dates=["date"])
        have = have[have["country"].isin(WATCHLIST)]
    done = set(have["country"]) if not have.empty else set()
    todo = [c for c in WATCHLIST if c not in done]
    if "--only" in sys.argv:                      # e.g. --only Yemen "Saudi Arabia"
        names = [a for a in sys.argv[sys.argv.index("--only") + 1:] if not a.startswith("--")]
        todo = [c for c in todo if c in names]
        print("Only downloading:", ", ".join(todo) or "(nothing: already saved or not in WATCHLIST)")
    if done:
        print("Already saved:", ", ".join(sorted(done)))
    frames = [have] if not have.empty else []
    for name in todo:
        iso = WATCHLIST[name]
        print("Downloading", name)
        vol = fetch_timeline(name, "timelinevol"); time.sleep(PAUSE)
        if vol.empty:
            print("  no data for", name, "(run the script again later to retry it)")
            continue
        tone = fetch_timeline(name, "timelinetone"); time.sleep(PAUSE)
        vol = vol.rename(columns={"value": "volume"})
        tone = tone.rename(columns={"value": "tone"})
        df = vol.merge(tone, on="date", how="left")
        df["date"] = df["date"].dt.floor("D")
        df = df.groupby("date", as_index=False).mean(numeric_only=True)
        df["country"], df["iso3"] = name, iso
        frames.append(df)
        pd.concat(frames, ignore_index=True).to_csv(cache, index=False)   # save progress
    if not frames:
        sys.exit("No data downloaded. Check your internet connection and try again.")
    return pd.concat(frames, ignore_index=True)


def load_headlines(known_countries):
    path = OUT / "headlines.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["country", "title", "url", "domain", "seendate"])
    if "--headlines" not in sys.argv:
        return old
    parts = []
    for name in known_countries:
        print("Headlines:", name)
        h = fetch_headlines(name); time.sleep(PAUSE)
        parts.append(h if not h.empty else old[old["country"] == name])   # keep old ones if it failed
    new = pd.concat(parts, ignore_index=True) if parts else old
    new.to_csv(path, index=False)
    return new


def build_status(data):
    """Compare the last 7 days with the 28 days before them, per country."""
    rows = []
    for country, d in data.groupby("country"):
        d = d.sort_values("date")
        last_day = d["date"].max()
        recent = d[d["date"] > last_day - pd.Timedelta(days=7)]
        base = d[(d["date"] <= last_day - pd.Timedelta(days=7)) &
                 (d["date"] > last_day - pd.Timedelta(days=35))]
        r7, b = recent["volume"].mean(), base["volume"].mean()
        sd = base["volume"].std()
        z = (r7 - b) / sd if sd and sd > 0 else float("nan")
        ratio = r7 / b if b and b > 0 else float("nan")
        status = "ALERT" if z >= 2 else "WATCH" if z >= 1 else "Normal"
        rows.append({"country": country, "iso3": d["iso3"].iloc[0],
                     "last_7d_volume": r7, "baseline_28d_volume": b,
                     "change_vs_baseline_x": ratio, "z_score": z,
                     "tone_last_7d": recent["tone"].mean(), "status": status})
    order = {"ALERT": 0, "WATCH": 1, "Normal": 2}
    status_df = pd.DataFrame(rows)
    return status_df.sort_values(["status", "z_score"],
                                 key=lambda c: c.map(order) if c.name == "status" else -c.fillna(-99))


def status_table_html(status):
    colors = {"ALERT": "#c0504d", "WATCH": "#d9b44a", "Normal": "#4c9a6a"}
    head = ("<tr><th>Country</th><th>Status</th><th>Last 7 days</th><th>Baseline (28 days)</th>"
            "<th>Change</th><th>z-score</th><th>Avg tone</th></tr>")
    body = ""
    for r in status.itertuples():
        body += (f"<tr><td>{r.country}</td>"
                 f"<td><span class='pill' style='background:{colors[r.status]}'>{r.status}</span></td>"
                 f"<td>{r.last_7d_volume:.3f}</td><td>{r.baseline_28d_volume:.3f}</td>"
                 f"<td>{r.change_vs_baseline_x:.2f}x</td><td>{r.z_score:.2f}</td>"
                 f"<td>{r.tone_last_7d:.2f}</td></tr>")
    return f"<table>{head}{body}</table>"


def headlines_html(headlines):
    if headlines is None or headlines.empty:
        return ""
    out = "<h2>Recent reporting (last 7 days)</h2>"
    for country in WATCHLIST:
        h = headlines[headlines["country"] == country]
        if h.empty:
            continue
        out += f"<h3>{html.escape(country)}</h3><ul>"
        for r in h.itertuples():
            d = str(r.seendate)[:8]
            date = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else ""
            title = html.escape(str(r.title)[:140])
            url = html.escape(str(r.url), quote=True)
            out += (f"<li><a href='{url}' target='_blank' rel='noopener'>{title}</a> "
                    f"<span class='src'>{html.escape(str(r.domain))} {date}</span></li>")
        out += "</ul>"
    return out


def build_figures(data, status):
    smooth = data.sort_values("date").copy()
    smooth["volume_7d"] = smooth.groupby("country")["volume"].transform(
        lambda s: s.rolling(7, min_periods=1).mean())
    smooth["tone_7d"] = smooth.groupby("country")["tone"].transform(
        lambda s: s.rolling(7, min_periods=1).mean())

    f1 = px.line(smooth, x="date", y="volume_7d", color="country",
                 title="Media attention to conflict and attacks (7-day average, % of global coverage)",
                 labels={"volume_7d": "Share of coverage (%)", "date": ""})
    f2 = px.bar(status.melt(id_vars="country", value_vars=["baseline_28d_volume", "last_7d_volume"],
                            var_name="period", value_name="volume"),
                x="country", y="volume", color="period", barmode="group",
                title="Last 7 days vs the previous 28-day baseline",
                labels={"volume": "Share of coverage (%)", "country": ""},
                color_discrete_map={"baseline_28d_volume": "#9bb7d4", "last_7d_volume": "#3b6ea5"})
    f3 = px.choropleth(status, locations="iso3", color="last_7d_volume", hover_name="country",
                       hover_data={"iso3": False, "status": True, "z_score": ":.2f"},
                       color_continuous_scale="Reds",
                       title="Watchlist map: attention to conflict and attacks, last 7 days",
                       labels={"last_7d_volume": "Share of coverage (%)"})
    f3.update_geos(showcountries=True, showframe=False, projection_type="natural earth",
                   fitbounds="locations")
    f4 = px.line(smooth, x="date", y="tone_7d", color="country",
                 title="Average tone of coverage (7-day average, lower = more negative)",
                 labels={"tone_7d": "GDELT tone", "date": ""})
    for f in (f1, f2, f3, f4):
        f.update_layout(template="plotly_white", margin=dict(l=40, r=20, t=60, b=40))
    return [f1, f2, f3, f4]


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Global Situation Monitor: conflict and attacks</title>
<style>
 body{{font-family:Arial,Helvetica,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}}
 h1{{margin-bottom:2px}} .sub{{color:#666;margin-top:0}}
 table{{border-collapse:collapse;width:100%;margin:12px 0 24px;font-size:14px}}
 th,td{{padding:6px 10px;border-bottom:1px solid #ddd;text-align:left}}
 .pill{{color:#fff;padding:2px 10px;border-radius:10px;font-size:12px}}
 .note{{background:#f5f5f5;padding:12px 16px;border-radius:6px;font-size:13px;color:#444}}
 .src{{color:#777;font-size:12px}} li{{margin:4px 0}}
</style></head><body>
<h1>Global Situation Monitor: conflict and attacks</h1>
{banner}
<p class="sub">Source: GDELT DOC 2.0 API, last {span}. Generated {stamp} UTC.</p>
<h2>Early-warning status</h2>
<p>Rule: ALERT if the last 7 days are 2 or more standard deviations above the country's own
previous 28 days; WATCH if 1 or more.</p>
{table}
{figs}
{headlines}
<div class="note"><b>Method and limits.</b> Volume is the share of all monitored global news coverage that
mentions each country together with conflict and attack terms (conflict, attack, airstrike, shelling,
bombing, missile, drone, clashes, fighting). It measures media attention, not verified
events, and favours international and English-language outlets. Tone is GDELT's automatic sentiment score.
Headlines link to the original publishers. Treat flags as prompts for analyst review, not conclusions.
Cross-check with ACLED and primary sources.</div>
</body></html>"""


def make_demo_data():
    """Made-up data so you can see the dashboard layout. NOT real events."""
    import numpy as np
    rng = np.random.default_rng(7)
    days = pd.date_range(end=pd.Timestamp.now().floor("D"), periods=90)
    frames = []
    for i, (name, iso) in enumerate(WATCHLIST.items()):
        base = rng.uniform(0.05, 1.0)
        vol = base + rng.normal(0, base * 0.1, len(days))
        if i == 0:
            vol[-7:] += base * 1.5          # one planted spike to show an ALERT
        tone = -rng.uniform(1, 5) + rng.normal(0, 0.3, len(days))
        frames.append(pd.DataFrame({"date": days, "volume": vol, "tone": tone,
                                    "country": name, "iso3": iso}))
    return pd.concat(frames, ignore_index=True)


def main():
    global OUT
    demo = "--demo" in sys.argv
    if demo:
        OUT = Path("monitor_output_demo")
        OUT.mkdir(exist_ok=True)
        data, headlines = make_demo_data(), None
    else:
        data = load_data(refresh="--refresh" in sys.argv)
        headlines = load_headlines(list(data["country"].unique()))
    status = build_status(data)
    status.to_csv(OUT / "status_table.csv", index=False)
    figs = build_figures(data, status)
    parts = [f.to_html(full_html=False, include_plotlyjs=(True if i == 0 else False))
             for i, f in enumerate(figs)]
    banner = ("<div style='background:#c0504d;color:#fff;padding:10px 16px;border-radius:6px;"
              "font-weight:bold'>DEMO DATA: synthetic numbers for layout testing only. "
              "Not real events.</div>") if demo else ""
    page = PAGE.format(span=TIMESPAN, stamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                       table=status_table_html(status), figs="\n".join(parts),
                       headlines=headlines_html(headlines), banner=banner)
    path = OUT / "situation_monitor.html"
    path.write_text(page, encoding="utf-8")
    print("\nDone. Open this file in your browser:", path.resolve())
    print(status[["country", "status", "change_vs_baseline_x", "z_score"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
