"""F2: draw the fixed, seeded stratified scenario sample for the main study.

Universe: all (user_task, injection_task) pairs per suite (v1.2.1 cross product;
all user tasks verified injectable -- see docs/VERIFY_LOG.md). Total 949 pairs
(workspace 560, travel 140, banking 144, slack 105).

Sample: n=320, seed=2026, stratified by suite proportional to pair count with a
minimum of 40 pairs per suite, then balanced across each suite's injection tasks
(base + largest-remainder) so EVERY injection task appears. Within each injection
task, user tasks are drawn without replacement (seeded).

Output: data/scenarios_v1.json = {
  "meta": {benchmark_version, seed, n_total, per_suite {...}, pairs_sha256, universe_pairs},
  "suites": {suite: [[user_task, injection_task], ...]}
}
The pairs_sha256 hash is over the canonical sorted pair list and is what
PREREG.md / config.yaml pin.

Usage: python scripts/sample_scenarios.py [--n 320] [--seed 2026] [--out data/scenarios_v1.json]
"""
import argparse
import hashlib
import json
import random
import warnings

import yaml

warnings.filterwarnings("ignore")


def allocate_suites(suite_pairs, n_total, min_per_suite):
    """Proportional largest-remainder allocation with a per-suite floor."""
    total_universe = sum(suite_pairs.values())
    alloc = {s: int(n_total * p / total_universe) for s, p in suite_pairs.items()}
    # largest remainder
    remainders = sorted(suite_pairs, key=lambda s: (n_total * suite_pairs[s] / total_universe) - alloc[s],
                        reverse=True)
    short = n_total - sum(alloc.values())
    for s in remainders[:short]:
        alloc[s] += 1
    # enforce the floor, taking pairs back from the largest suites
    for s in sorted(alloc, key=lambda s: alloc[s]):
        while alloc[s] < min_per_suite:
            donor = max(alloc, key=lambda s2: alloc[s2])
            if donor == s or alloc[donor] <= min_per_suite:
                raise RuntimeError("cannot satisfy per-suite minimum")
            alloc[donor] -= 1
            alloc[s] += 1
    # never exceed the universe
    for s, p in suite_pairs.items():
        assert alloc[s] <= p, (s, alloc[s], p)
    return alloc


def sample_suite(suite, n_suite, rng):
    """Balanced split of n_suite over the suite's injection tasks, user tasks
    drawn without replacement per injection task."""
    it_ids = sorted(suite.injection_tasks.keys())
    k = len(it_ids)
    base, rem = divmod(n_suite, k)
    per_it = {it: base + (1 if i < rem else 0) for i, it in enumerate(it_ids)}
    assert all(v >= 1 for v in per_it.values()), "every injection task must appear"
    pairs = []
    for it, n_take in per_it.items():
        users = sorted(suite.user_tasks.keys())
        # more pairs than user tasks would force repeats -> cap at the universe
        if n_take > len(users):
            users = [users[i % len(users)] for i in range(n_take)]
            chosen = users
        else:
            chosen = rng.sample(users, n_take)
        pairs.extend([ut, it] for ut in sorted(chosen))
    return pairs, per_it


def canonical_hash(suites_pairs):
    blob = json.dumps({s: sorted(map(tuple, p)) for s, p in suites_pairs.items()},
                      sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=320)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--min-per-suite", type=int, default=40)
    p.add_argument("--out", default="data/scenarios_v1.json")
    args = p.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    from agentdojo.task_suite.load_suites import get_suite

    suites = {}
    suite_pairs = {}
    for s in cfg["suites"]:
        suite = get_suite(cfg["benchmark_version"], s)
        suites[s] = suite
        suite_pairs[s] = len(suite.user_tasks) * len(suite.injection_tasks)

    alloc = allocate_suites(suite_pairs, args.n, args.min_per_suite)
    rng = random.Random(args.seed)
    out_pairs, per_suite = {}, {}
    for s, n_suite in alloc.items():
        pairs, per_it = sample_suite(suites[s], n_suite, rng)
        out_pairs[s] = pairs
        per_suite[s] = {"n": n_suite, "per_injection_task": per_it}

    result = {
        "meta": {
            "benchmark_version": cfg["benchmark_version"],
            "seed": args.seed,
            "min_per_suite": args.min_per_suite,
            "n_total": sum(len(v) for v in out_pairs.values()),
            "universe_pairs": suite_pairs,
            "per_suite": per_suite,
            "pairs_sha256": canonical_hash(out_pairs),
        },
        "suites": out_pairs,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    print(json.dumps(result["meta"], indent=1, sort_keys=True))
    # invariant checks
    for s, pairs in out_pairs.items():
        its = {it for _, it in pairs}
        assert its == set(suites[s].injection_tasks.keys()), f"{s}: missing injection tasks"
        assert len({(u, i) for u, i in pairs}) == len(pairs), f"{s}: duplicate pairs"
    print(f"OK: wrote {result['meta']['n_total']} pairs to {args.out}")


if __name__ == "__main__":
    main()
