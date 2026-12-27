"""Download the two public hourly series the model needs.  No API key, no account.

1. PM2.5 and PM10 from the Open-Meteo air-quality API (CAMS global reanalysis,
   0.4 deg, values in ug/m3):  https://open-meteo.com/en/docs/air-quality-api
2. Meteorology from the Open-Meteo historical weather API (ERA5 reanalysis,
   0.25 deg):                  https://open-meteo.com/en/docs/historical-weather-api

Both are written to data/raw/ with the exact request bounds recorded in
data/raw/SOURCES.json.  Run:  python3 fetch_data.py
"""
import json, os, time, urllib.request
import pandas as pd

SITES = {"delhi_center": (28.6139, 77.2090), "anand_vihar": (28.6469, 77.3161)}
AQ_VARS = ["pm2_5", "pm10"]
MET_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
            "wind_direction_10m", "precipitation", "boundary_layer_height"]
AQ_BASE = "https://air-quality-api.open-meteo.com/v1/air-quality"
MET_BASE = "https://archive-api.open-meteo.com/v1/archive"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
YEARS = range(2022, 2027)
END_2026 = "2026-12-21"

def pull(base, lat, lon, start, end, variables):
    url = (f"{base}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
           f"&hourly={','.join(variables)}&timezone=Asia%2FKolkata")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return url, json.load(r)
        except Exception as e:
            print(f"  retry {attempt+1} ({e})", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed {url}")

def to_frame(d):
    df = pd.DataFrame(d["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)

os.makedirs(OUT, exist_ok=True)
log = {"air_quality_api": AQ_BASE, "met_api": MET_BASE, "requests": []}

for name, (lat, lon) in SITES.items():
    frames = []
    for y in YEARS:
        start, end = f"{y}-01-01", (f"{y}-12-31" if y < 2026 else END_2026)
        url, d = pull(AQ_BASE, lat, lon, start, end, AQ_VARS)
        frames.append(to_frame(d))
        log["requests"].append({"file": f"pm25_{name}.csv", "url": url})
        print(f"{name} {y}: {len(frames[-1])} rows (grid {d['latitude']},{d['longitude']})", flush=True)
        time.sleep(1)
    df = pd.concat(frames).drop_duplicates("time").sort_values("time").reset_index(drop=True)
    df.to_csv(os.path.join(OUT, f"pm25_{name}.csv"), index=False)
    print(f"wrote pm25_{name}.csv rows={len(df)}", flush=True)

frames = []
for y in YEARS:
    start, end = f"{y}-01-01", (f"{y}-12-31" if y < 2026 else END_2026)
    url, d = pull(MET_BASE, *SITES["delhi_center"], start, end, MET_VARS)
    frames.append(to_frame(d))
    log["requests"].append({"file": "met_era5_delhi.csv", "url": url})
    print(f"met {y}: {len(frames[-1])} rows", flush=True)
    time.sleep(1)
met = pd.concat(frames).drop_duplicates("time").sort_values("time").reset_index(drop=True)
met.to_csv(os.path.join(OUT, "met_era5_delhi.csv"), index=False)
print(f"wrote met_era5_delhi.csv rows={len(met)}", flush=True)

with open(os.path.join(OUT, "SOURCES.json"), "w") as f:
    json.dump(log, f, indent=1)
