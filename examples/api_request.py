"""Example client request against the NeuralFactor REST API (`POST /v1/alpha/predict`)."""

from __future__ import annotations

import json
import urllib.request


def main(base_url: str = "http://127.0.0.1:8000") -> None:
    payload = {
        "observations": [
            {
                "symbol": "AAA",
                "timestamp": "2026-12-05",
                "factors": {"momentum_3m": 1.1, "realized_vol_21": -0.3, "amihud_21": 0.2},
            },
            {
                "symbol": "FPT",
                "timestamp": "2026-12-05",
                "factors": {"momentum_3m": 0.6, "realized_vol_21": -0.5, "amihud_21": -0.1},
            },
            {
                "symbol": "VCB",
                "timestamp": "2026-12-05",
                "factors": {"momentum_3m": -0.8, "realized_vol_21": 0.9, "amihud_21": 0.4},
            },
        ],
        "context": {
            "2026-12-05": {"realized_vol_regime": 0.35, "liquidity_stress": -0.15},
        },
        "as_of": "2026-12-05",
        "normalize": True,
    }

    req = urllib.request.Request(
        url=f"{base_url}/v1/alpha/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        print(json.dumps(body, indent=2))


if __name__ == "__main__":
    main()
