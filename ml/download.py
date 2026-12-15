from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path

import certifi

TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def download_telco_churn(dest: str | Path = "data/telco_churn.csv") -> Path:
    out_path = Path(dest)
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(TELCO_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        out_path.write_bytes(resp.read())
    return out_path


if __name__ == "__main__":
    path = download_telco_churn()
    print(f"Downloaded: {path}")
