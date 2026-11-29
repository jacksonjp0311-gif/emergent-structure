"""Run a few seeds and print whether structure appeared."""
from __future__ import annotations

import json

from .measure import run


def main() -> None:
    rows = [run(seed=s) for s in range(5)]
    hits = sum(1 for r in rows if r["appeared"])
    print(json.dumps({"hits": hits, "runs": rows}, indent=2))


if __name__ == "__main__":
    main()
