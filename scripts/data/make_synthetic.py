"""Synthetic plant data with the same schema as data/interim/.

    uv run python scripts/data/make_synthetic.py                      # 14 days -> data/sample/
    uv run python scripts/data/make_synthetic.py --days 60 --seed 3 --out data/sample_60d

Needs no plant data, so the code can be shared and tested without it. Every series is
sampled at its real native rate (1, 30 or 60 min), with no missing values:
    - sky: each day is clear, variable or overcast/dusty; a clear-sky index process
      (cloud shadows on variable days) multiplies pvlib clear-sky irradiance
    - power = min(1.75 x POA, 1640 MW); one curtailment setpoint is inserted and listed in
      exclusions.parquet, like the real pipeline would
    - IRBT (30 min, instantaneous) follows ground temperature under clear sky and drops
      under cloud; MERRA-2 fields are hourly averages stamped at :30, with magnitudes
      taken from the real data
Plant coordinates and capacity are the real ones, so the solar geometry is realistic.

Also writes what target and sample construction provide for the real data, so loaders can be tested end to end:
    target.parquet   same columns as data/processed/<fold>/target.parquet, with the generator's own
                     clear-sky power (1.75 x clear-sky POA, capped)
    folds.yaml       one fold: first 70 % of days train, next 15 % val, last 15 % test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.features.solar import location  # noqa: E402

CAP = 1640.0
TZ = "Asia/Dubai"

SENSOR = {  # series_id: (unit, group)
    "active_power": ("MW", "power"), "poa_irrad": ("W/m2", "irradiance"), "ghi": ("W/m2", "irradiance"),
    "temperature": ("degC", "weather"), "humidity": ("%", "weather"),
    "wind_speed": ("m/s", "weather"), "wind_direction": ("deg", "weather"),
}
# MERRA-2 fields: (mean, std, unit, source), from the real 2023-2025 series
MERRA = {
    "BCFLUXU": (3.55e-06, 6.54e-06, "kg m-1 s-1", "merra2_aer"),
    "BCFLUXV": (-8.35e-07, 3.19e-06, "kg m-1 s-1", "merra2_aer"),
    "OCFLUXU": (2.32e-05, 3.26e-05, "kg m-1 s-1", "merra2_aer"),
    "OCFLUXV": (-3.99e-06, 1.69e-05, "kg m-1 s-1", "merra2_aer"),
    "SSFLUXU": (5.93e-05, 0.00016, "kg m-1 s-1", "merra2_aer"),
    "SSFLUXV": (-7.17e-05, 0.000164, "kg m-1 s-1", "merra2_aer"),
    "SUFLUXU": (1.88e-05, 4.17e-05, "kg m-1 s-1", "merra2_aer"),
    "SUFLUXV": (-1.06e-05, 2.9e-05, "kg m-1 s-1", "merra2_aer"),
    "SO4SMASS": (3.03e-09, 1.63e-09, "kg m-3", "merra2_aer"),
    "SSSMASS": (3.57e-08, 4.07e-08, "kg m-3", "merra2_aer"),
    "OCSMASS": (1.59e-09, 1.02e-09, "kg m-3", "merra2_aer"),
    "BCSMASS": (6.05e-10, 3.65e-10, "kg m-3", "merra2_aer"),
    "SSEXTTAU": (0.0287, 0.0235, "1", "merra2_aer"),
    "BCEXTTAU": (0.0103, 0.00358, "1", "merra2_aer"),
    "SUEXTTAU": (0.0706, 0.0353, "1", "merra2_aer"),
    "OCEXTTAU": (0.0205, 0.0096, "1", "merra2_aer"),
    "DUEXTTAU": (0.257, 0.174, "1", "merra2_dust"),
    "DUFLUXU": (0.00064, 0.00192, "kg m-1 s-1", "merra2_dust"),
    "DUFLUXV": (-0.000262, 0.00192, "kg m-1 s-1", "merra2_dust"),
    "DUSMASS": (2.87e-07, 2.42e-07, "kg m-3", "merra2_dust"),
    "TOTEXTTAU": (0.387, 0.208, "1", "merra2_dust"),
}


def ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    """Unit-variance AR(1) noise."""
    x = np.empty(n)
    x[0] = rng.standard_normal()
    eps = rng.standard_normal(n) * np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


def sky_index(rng: np.random.Generator, idx: pd.DatetimeIndex) -> tuple[pd.Series, list[str]]:
    """Clear-sky index per minute and the sky class of each day."""
    kc = pd.Series(1.0, index=idx)
    classes = []
    for day, minutes in kc.groupby(idx.date).groups.items():
        cls = rng.choice(["clear", "variable", "overcast"], p=[0.6, 0.3, 0.1])
        classes.append(cls)
        n = len(minutes)
        if cls == "clear":
            k = 1.0 + 0.01 * ar1(rng, n, 0.95)
        elif cls == "overcast":  # heavy dust or haze: low and smooth
            k = rng.uniform(0.45, 0.7) + 0.05 * ar1(rng, n, 0.995)
        else:  # passing cloud shadows of 2-25 min, with cloud-edge enhancement
            k = np.ones(n) + 0.02 * ar1(rng, n, 0.9)
            t = 0
            while t < n:
                t += int(rng.exponential(25))
                dur = int(rng.integers(2, 26))
                k[t:t + dur] *= rng.uniform(0.25, 0.7)
                if t + dur < n:
                    k[t + dur:t + dur + 2] *= 1.15
                t += dur
        kc.loc[minutes] = np.clip(k, 0.05, 1.4)
    return kc, classes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=14)
    p.add_argument("--start", default="2024-03-01")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "sample")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    idx = pd.date_range(args.start, periods=args.days * 1440, freq="1min", tz=TZ)
    loc = location()
    cs = loc.get_clearsky(idx, model="ineichen")
    elev = loc.get_solarposition(idx).elevation
    kc, classes = sky_index(rng, idx)

    ghi = cs.ghi * kc
    poa_cs = (cs.dni + cs.dhi).where(elev > 0, 0) * np.clip(elev / 5, 0, 1)  # tracker faces the sun
    poa = poa_cs * kc
    power = np.minimum(1.75 * poa, CAP) + 3 * ar1(rng, len(idx), 0.8) * (poa > 5)
    power = power.clip(lower=0)

    # one curtailment setpoint on the first clear day, recorded as an exclusion
    exclusions = []
    clear_days = [d for d, c in zip(sorted(set(idx.date)), classes) if c == "clear"]
    if clear_days:
        d = pd.Timestamp(clear_days[0], tz=TZ)
        s, e = d + pd.Timedelta(hours=11), d + pd.Timedelta(hours=13)
        power.loc[s:e] = np.minimum(power.loc[s:e], 700.0)
        exclusions.append({"start": s, "end": e, "reason": "curtailment", "series_id": "active_power",
                           "minutes": 121, "detail": "synthetic setpoint at 700 MW"})

    hour = idx.hour + idx.minute / 60
    diurnal = np.sin(np.pi * (hour - 8) / 12)
    temp = 27 + 8 * diurnal + 1.5 * ar1(rng, len(idx), 0.999)
    sensor = pd.DataFrame({
        "active_power": power, "poa_irrad": poa, "ghi": ghi, "temperature": temp,
        "humidity": np.clip(55 - 25 * diurnal + 5 * ar1(rng, len(idx), 0.999), 5, 100),
        "wind_speed": np.clip(4 + 1.5 * diurnal + 1.2 * ar1(rng, len(idx), 0.99), 0, None),
        "wind_direction": (250 + np.cumsum(rng.normal(0, 2, len(idx)))) % 360,
    }, index=idx)

    rows = []

    def write(series_id: str, values: pd.Series, unit: str, group: str, source: str, rate: int, vtype: str, marks: str):
        pd.DataFrame({"timestamp_gst": values.index, "value": values.to_numpy(), "filled": False, "flag": ""}) \
            .to_parquet(args.out / f"{series_id}.parquet", index=False)
        rows.append({"series_id": series_id, "source": source, "unit": unit, "group": group, "rate_min": rate,
                     "value_type": vtype, "timestamp_marks": marks})

    for sid, (unit, group) in SENSOR.items():
        write(sid, sensor[sid], unit, group, "sensor", 1, "instantaneous", "instant")

    # IRBT: instantaneous, every 30 min; clear sky -> ground temperature, cloud -> colder tops
    t30 = idx[idx.minute % 30 == 0]
    ground = 292 + 25 * np.clip(diurnal[idx.minute % 30 == 0], 0, None)
    cloudiness = (1 - kc.loc[t30].clip(upper=1)).to_numpy()
    irbt = np.round(ground - 60 * cloudiness + 2 * rng.standard_normal(len(t30)))
    write("IRBT_K", pd.Series(irbt, index=t30), "K", "satellite", "irbt", 30, "instantaneous image", "instant")

    # MERRA-2: hourly averages stamped at the midpoint (:30)
    hourly_kc = kc.resample("60min").mean()
    mid = hourly_kc.index + pd.Timedelta(minutes=30)
    for sid, (mean, std, unit, source) in MERRA.items():
        v = mean + std * ar1(rng, len(mid), 0.97)
        if sid.endswith(("EXTTAU", "SMASS")):
            v = np.abs(v)
        write(sid, pd.Series(v, index=mid), unit, "satellite", source, 60, "1-hour average", "centre")
    cld = np.clip(1 - hourly_kc.to_numpy() + 0.1 * rng.standard_normal(len(mid)), 0, 1)
    write("CLDTOT", pd.Series(cld, index=mid), "1", "satellite", "merra2_cloud", 60, "1-hour average", "centre")
    write("TAUTOT", pd.Series(12 * cld ** 2, index=mid), "1", "satellite", "merra2_cloud", 60, "1-hour average", "centre")

    # target and a single fold, as target and sample construction provide for the real data
    p_clear = np.minimum(1.75 * poa_cs, CAP)
    excluded = pd.Series(False, index=idx)
    for e in exclusions:
        excluded.loc[e["start"]:e["end"]] = True
    kstar = (power / p_clear.where(p_clear > 1e-6)).clip(0, 1.5).fillna(0.0)
    days = sorted(set(idx.date))
    n_tr, n_va = round(0.7 * len(days)), round(0.15 * len(days))
    blocks = {"train": days[:n_tr], "val": days[n_tr:n_tr + n_va], "test": days[n_tr + n_va:]}
    split = pd.Series("none", index=idx)
    for b, dd in blocks.items():
        split[pd.Series(idx.date, index=idx).isin(dd)] = b
    pd.DataFrame({"power_mw": power, "p_clear_mw": p_clear, "poa_clear": poa_cs, "ghi_clear": cs.ghi,
                  "kstar": kstar, "elevation": elev, "excluded": excluded, "split": split}) \
        .rename_axis("timestamp_gst").reset_index().to_parquet(args.out / "target.parquet", index=False)
    (args.out / "folds.yaml").write_text(yaml.safe_dump(
        {"fold1": {b: [d.isoformat() for d in dd] for b, dd in blocks.items()}}, sort_keys=False))

    pd.DataFrame(rows).to_csv(args.out / "series.csv", index=False)
    pd.DataFrame(exclusions, columns=["start", "end", "reason", "series_id", "minutes", "detail"]) \
        .to_parquet(args.out / "exclusions.parquet", index=False)
    print(f"wrote {len(rows)} series, {args.days} days ({', '.join(classes)}) to {args.out}")


if __name__ == "__main__":
    main()
