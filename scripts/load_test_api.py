"""HTTP load test for POST /score: N requests at fixed concurrency, latency percentiles.

    python scripts/load_test_api.py --raw data/raw/HI-Small_Trans.csv --n 20000 --concurrency 32

Run `scripts/reset_stack.sh` first, or point at a fresh REDIS_NAMESPACE, so state starts empty.
Requests are sent concurrently, so they are NOT applied in strict stream order; this measures
service latency/throughput, not feature parity (that is what the Kafka path and tests check).
"""
import argparse
import asyncio
import json
import time

import httpx
import numpy as np

from ringbreaker.data import load_transactions
from ringbreaker.replay import to_message


async def main(a) -> None:
    msgs = [to_message(t) for t in load_transactions(a.raw).head(a.n).iter_rows(named=True)]
    lat = np.empty(len(msgs))
    sem = asyncio.Semaphore(a.concurrency)
    async with httpx.AsyncClient(base_url=a.url, timeout=30,
                                 limits=httpx.Limits(max_connections=a.concurrency)) as c:
        async def one(i: int) -> None:
            async with sem:
                t0 = time.perf_counter()
                r = await c.post("/score", json=msgs[i])
                r.raise_for_status()
                lat[i] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(len(msgs))))
        wall = time.perf_counter() - t0
    lat = lat[len(lat) // 10:]  # drop warm-up
    print(json.dumps({"requests": len(msgs), "concurrency": a.concurrency, "throughput_rps": round(len(msgs) / wall),
                      "latency_ms": {p: round(float(np.percentile(lat, q)), 2)
                                     for p, q in (("p50", 50), ("p95", 95), ("p99", 99))}}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--concurrency", type=int, default=32)
    asyncio.run(main(ap.parse_args()))
