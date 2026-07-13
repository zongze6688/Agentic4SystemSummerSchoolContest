#!/usr/bin/env python3
import json
import sys


request = json.load(sys.stdin)


def legal(candidate):
    if request["workspace"] < candidate["workspace"]:
        return False
    if request["alignment"] < candidate["alignment"]:
        return False
    div = max(1, int(candidate["divisibility"]))
    return request["m"] % div == 0 and request["n"] % div == 0 and request["k"] % div == 0


priority = {"vectorized": 0, "tiled": 1, "naive": 2}
candidates = [item for item in request["candidates"] if legal(item)]
if not candidates:
    candidates = list(request["candidates"])
selected = min(candidates, key=lambda item: priority.get(item["id"], 99))
json.dump({"kernel_id": selected["id"]}, sys.stdout, sort_keys=True)
sys.stdout.write("\n")
