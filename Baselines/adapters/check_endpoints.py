from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import DEFAULT_ENDPOINTS, endpoint_health, load_endpoints, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe all configured native model endpoints.")
    parser.add_argument("--endpoints", type=Path, default=DEFAULT_ENDPOINTS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    endpoints = load_endpoints(args.endpoints)
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        results = list(pool.map(endpoint_health, endpoints.values()))
    payload = {"all_healthy": all(item["status"] == "ok" for item in results), "results": results}
    if args.output:
        write_json(args.output, payload)
    for result in results:
        print(f"{result['endpoint']['name']}: {result['status']}")
        if result["error"]:
            print(f"  {result['error']}")
    raise SystemExit(0 if payload["all_healthy"] else 1)


if __name__ == "__main__":
    main()
