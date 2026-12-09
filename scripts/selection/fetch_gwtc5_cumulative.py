"""
Fetch the cumulative GWTC (through GWTC-5.0: O1, O2, O3, O4a, O4b) from GWOSC, 2026-11-17.
The per-release lists used before (GWTC-4.0 = O4a, GWTC-5.0 = O4b only) are not the GWTC-5.0 catalog; the cumulative
list "GWTC" is (391 events on 2026-11-17).

For every event: name, release, GPS time, default-PE medians of source-frame masses, chirp mass and redshift with
their 90% interval (upper_error, lower_error as served), FAR [1/yr], p_astro and network SNR (missing values left
empty).

Usage:  python scripts/selection/fetch_gwtc5_cumulative.py
Writes: data/gwtc50_cumulative_default_pe.csv
"""
import csv
import json
import time
import urllib.request

URL = "https://gwosc.org/api/v2/catalogs/GWTC/events?format=json&include-default-parameters=true"
FIELDS = ["mass_1_source", "mass_2_source", "redshift", "chirp_mass_source", "far", "p_astro", "network_matched_filter_snr",
          "chi_eff"]
WITH_ERRORS = ["mass_1_source", "mass_2_source", "redshift", "chirp_mass_source"]   # 90% interval half-widths kept too
OUT = "data/gwtc50_cumulative_default_pe.csv"

rows = []
url = URL
while url:
    request = urllib.request.Request(url, headers={"User-Agent": "generic-client/1.0"})
    page = json.loads(urllib.request.urlopen(request, timeout=120).read().decode("utf-8"))
    for event in page["results"]:
        values = {p["name"]: p.get("best") for p in event.get("default_parameters", [])}
        errors = {p["name"]: (p.get("upper_error"), p.get("lower_error")) for p in event.get("default_parameters", [])}
        row = {"event": event["name"], "release": event.get("catalog"), "gps": event.get("gps")}
        for name in FIELDS:
            row[name] = values.get(name)
        for name in WITH_ERRORS:
            upper, lower = errors.get(name, (None, None))
            row[f"{name}_upper"] = upper
            row[f"{name}_lower"] = lower
        rows.append(row)
    url = page.get("next")
    time.sleep(1)

with open(OUT, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["event", "release", "gps"] + FIELDS
                            + [f"{n}_{side}" for n in WITH_ERRORS for side in ("upper", "lower")])
    writer.writeheader()
    writer.writerows(rows)
print(f"wrote {OUT}: {len(rows)} events")
