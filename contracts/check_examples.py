"""Offline cross-reference and budget checks for bootstrap examples only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def load(name):
    return json.loads((ROOT / "examples" / name).read_text(encoding="utf-8"))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    t, p, r = (load(name) for name in (
        "topology.synthetic.json", "placement.synthetic.json", "benchmark.not-run.json"))
    require(t["scope"] == p["scope"] == r["scope"] == "synthetic", "scope")
    require(t["topology_id"] == p["topology_id"] == r["topology_id"], "topology identity")
    require(p["plan_id"] == r["plan_id"] and p["model"]["id"] == r["model_id"], "plan/model identity")
    devices = {d["id"]: d for d in t["devices"]}
    links = {l["id"]: l for l in t["links"]}
    require(len(devices) == len(t["devices"]), "duplicate device")
    require(len(links) == len(t["links"]), "duplicate link")
    for device in devices.values():
        require(all(link in links for link in device["link_ids"]), "unknown link")
    for edge in t["peer_access"]:
        require(edge["from"] in devices and edge["to"] in devices and edge["from"] != edge["to"], "invalid peer")
    covered = []
    used = set()
    for d in p["devices"]:
        require(d["id"] in devices and d["id"] not in used, "invalid/duplicate allocation")
        used.add(d["id"])
        require(d["budget_bytes"] <= devices[d["id"]]["memory_free_bytes"], "device budget exceeds free")
        require(sum(d["memory"].values()) <= d["budget_bytes"], "device allocation exceeds budget")
        for span in d["layers"]:
            require(0 <= span["start"] < span["end"], "invalid interval")
            covered.extend(range(span["start"], span["end"]))
    h = p["host"]
    require(h["budget_bytes"] <= t["host"]["memory_available_bytes"], "host budget exceeds free")
    require(sum(x["bytes"] for x in h["tensors"]) + sum(h[x] for x in ("workspace_bytes","reserve_bytes","other_bytes")) <= h["budget_bytes"], "host allocation exceeds budget")
    for span in h["layers"]:
        require(0 <= span["start"] < span["end"], "invalid host interval")
        covered.extend(range(span["start"], span["end"]))
    require(sorted(covered) == list(range(p["model"]["decoder_layers"])), "incomplete/overlapping layers")
    require(p["admission"] == "FIT_ESTIMATE", "synthetic fixture is not an admission")
    require(r["status"] == "NOT RUN" and not r["artifacts"], "invented execution")
    require(all(m["value"] is None and m["kind"] == "unavailable" and m["sample_count"] == 0 for m in r["metrics"]), "invented observation")
    print("Bootstrap example semantic checks PASS (synthetic only; not full schema or hardware qualification)")

if __name__ == "__main__":
    main()
