"""Prepare the unfiltered UCI series. No label-dependent sampling or IQR filter."""

from pathlib import Path
import hashlib, urllib.request, zipfile, shutil
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "MetroPT3(AirCompressor).csv"
SEED = 20260727
EVENTS = [
    (pd.Timestamp("2020-" + a), pd.Timestamp("2020-" + b))
    for a, b in [
        ("04-18 00:00", "04-18 23:59"),
        ("05-29 23:30", "05-30 06:00"),
        ("06-05 10:00", "06-07 14:30"),
        ("07-15 14:30", "07-15 19:00"),
    ]
]
METRO = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]
AI = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    if not RAW.exists():
        temp = DATA / "download.zip"
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip", temp
        )
        with (
            zipfile.ZipFile(temp) as ar,
            ar.open(RAW.name) as src,
            RAW.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        temp.unlink()
    assert (
        digest(RAW)
        == "db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24"
    )
    assert (
        digest(DATA / "ai4i2020.csv")
        == "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
    )
    assert (
        digest(DATA / "metropt_clean.csv")
        == "4ee519a4bb19d7bdc65ea5987dd3b5e7182fb7844ec6237c10266324715dffc2"
    )
    m = pd.read_csv(RAW, parse_dates=["timestamp"])
    assert (
        len(m) == 1516948
        and m.timestamp.is_monotonic_increasing
        and m.timestamp.is_unique
        and not m.isna().any().any()
    )
    m["status"] = 0
    for a, b in EVENTS:
        m.loc[m.timestamp.between(a, b), "status"] = 1
    assert m.status.sum() == 29954
    m[["timestamp", "status"] + METRO].to_pickle(DATA / "source.pkl")
    # Check the supplied secondary derivative against original measurements, without trusting a third-party index convention.
    d = pd.read_csv(DATA / "metropt_clean.csv", parse_dates=["timestamp"])
    z = m.set_index("timestamp").loc[d.timestamp]
    assert np.allclose(z[METRO].values, d[METRO].values, rtol=1e-10, atol=1e-10)
    assert np.array_equal(z.status.values, d.status.values)
    d.index = pd.Index(m.set_index("timestamp").index.get_indexer(d.timestamp))
    np.savetxt(DATA / "derivative_rows.txt", d.index, fmt="%d")
    print(
        "Source rows",
        len(m),
        "positive",
        m.status.sum(),
        "secondary rows verified",
        len(d),
    )


if __name__ == "__main__":
    prepare()
