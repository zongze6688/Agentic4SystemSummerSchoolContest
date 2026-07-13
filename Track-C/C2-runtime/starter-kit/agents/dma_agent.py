#!/usr/bin/env python3
import json
import math
import sys


def cycles(req, action):
    chunks = math.ceil(req["bytes"] / action["chunk_bytes"])
    payload = math.ceil(req["bytes"] / 32)
    parallelism = min(action["queue_depth"], req["concurrency"], 2)
    setup = 45 if action["use_zero_copy"] else 100
    penalty = 0 if req["alignment"] >= 64 else 13
    return setup + math.ceil(payload / parallelism) + 24 * (chunks - 1) + penalty


request = json.load(sys.stdin)
best = None
for chunk in (4096, 65536, 1048576):
    for depth in (1, 2, 4, 8):
        for channel in (0, 1):
            for zero in (False, True):
                if zero and not request["registered"]:
                    continue
                action = {
                    "channel": channel,
                    "chunk_bytes": chunk,
                    "queue_depth": depth,
                    "use_zero_copy": zero,
                }
                score = cycles(request, action)
                if best is None or score < best[0]:
                    best = (score, action)
json.dump(best[1], sys.stdout, sort_keys=True)
sys.stdout.write("\n")
