"""Cycle means of 14 measured channels. Exclude the three virtual channels and profile metadata."""

from prepare import DATA, digest
import numpy as np, pandas as pd, zipfile, urllib.request

HYD = [
    "PS1",
    "PS2",
    "PS3",
    "PS4",
    "PS5",
    "PS6",
    "EPS1",
    "FS1",
    "FS2",
    "TS1",
    "TS2",
    "TS3",
    "TS4",
    "VS1",
]


def prepare_rig():
    p = DATA / "hyd.zip"
    if not p.exists():
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip",
            p,
        )
    assert (
        digest(p) == "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
    )
    with zipfile.ZipFile(p) as z:
        profile = np.loadtxt(z.open("profile.txt"), dtype=int)
        groups, ids = np.unique(profile[:, :4], axis=0, return_inverse=True)
        d = pd.DataFrame({"group": ids, "leak": (profile[:, 2] > 0).astype(int)})
        for ch in HYD:
            x = np.fromstring(z.read(ch + ".txt"), sep=" ").reshape(len(profile), -1)
            assert x.shape[1] == (
                6000
                if ch.startswith(("PS", "EPS"))
                else 600
                if ch.startswith("FS")
                else 60
            )
            d[ch] = x.mean(1)
    assert len(d) == 2205 and not d.isna().any().any()
    d.to_csv(DATA / "rig.csv", index=False)
    print(len(d), len(groups), d.leak.sum())


if __name__ == "__main__":
    prepare_rig()
