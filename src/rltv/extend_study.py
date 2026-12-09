"""Extend completed 11x11 primary comparisons, referencing rather than copying old runs."""

import argparse
import json
from pathlib import Path

from rltv.overnight import (latest_attempt, make_manifest, save, source_hashes,
                            validate_run)


def build_extension(source, total_seeds=10):
    source = Path(source).resolve()
    if (source / ".batch.lock").exists():
        raise ValueError("Source batch is active or locked; do not extend a changing dataset")
    previous = json.loads((source / "manifest.json").read_text())
    if previous["source_sha256"] != source_hashes():
        raise ValueError("Training/probe source differs from the original study")
    old_seeds = previous["seeds"]
    if total_seeds <= len(old_seeds):
        raise ValueError("Requested total must exceed the existing final seed count")
    seeds = old_seeds + list(range(max(old_seeds) + 1, max(old_seeds) + 1 + total_seeds - len(old_seeds)))
    source_jobs = {j["name"]: j for j in previous["jobs"] if j["kind"] == "probe" or j.get("size") == 11}
    prototype = next(j["config"] for j in source_jobs.values() if j["kind"] == "train" and j["phase"] == "primary")
    manifest = make_manifest(sizes=(11,), seeds=tuple(seeds), steps=prototype["total_steps"],
        epsilon_decay=prototype["agent"]["epsilon_decay_steps"], smoke=previous["smoke"],
        probes=any(j["kind"] == "probe" for j in source_jobs.values()))
    referenced = 0
    for job in manifest["jobs"]:
        if job["name"] not in source_jobs:
            if job["phase"] != "primary":
                raise ValueError("Extension would unexpectedly add pilots/controls; inspect source coverage")
            continue
        original = source_jobs[job["name"]]
        if job.get("config") != original.get("config") or job.get("updates") != original.get("updates"):
            raise ValueError(f"Shared settings changed: {job['name']}")
        attempt = latest_attempt(source, original)
        if attempt is None:
            raise ValueError(f"Source run was not started: {job['name']}")
        path = (source / attempt["path"]).resolve()
        validate_run(path, original, previous)
        job["reference"] = str(path)
        referenced += 1
    new_jobs = [j for j in manifest["jobs"] if "reference" not in j]
    manifest["extension"] = {"source": str(source), "original_seeds": old_seeds,
        "new_seeds": [s for s in seeds if s not in old_seeds], "referenced_jobs": referenced,
        "new_training_runs": len(new_jobs), "new_training_steps": sum(j["config"]["total_steps"] for j in new_jobs),
        "interpretation": "Exploratory extension chosen after inspecting original results; report new seeds separately too"}
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/overnight"))
    parser.add_argument("--output", type=Path, default=Path("results/seed_extension_11"))
    parser.add_argument("--total-seeds", type=int, default=10)
    args = parser.parse_args()
    manifest = build_extension(args.source, args.total_seeds)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "configs").mkdir()
    for job in manifest["jobs"]:
        if job["kind"] == "train":
            save(args.output / "configs" / f"{job['name']}.json", job["config"])
    save(args.output / "manifest.json", manifest)
    print(json.dumps(manifest["extension"], indent=2))
    print("Prepared only. Execute with: python -u -m rltv.overnight --output " + str(args.output) + " --resume --workers 2")


if __name__ == "__main__":
    main()
