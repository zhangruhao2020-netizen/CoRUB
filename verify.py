"""Recompute the reported summary statistics using only local CSV files."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles, stdev


ROOT = Path(__file__).resolve().parent
SEEDS = ("800546295", "553418923", "836029426")


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(name, count):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check(len(rows) == count, name)
    return rows


def rounded(value):
    return round(value, 2)


def accuracy():
    benchmarks = {}
    for row in read("table1_benchmarks", 5):
        score = float(row["corub_miou_pct"])
        benchmarks[row["model"], row["dataset"]] = score
        diff = score - float(row["published_miou_pct"])
        check(rounded(diff) == float(row["delta_vs_published_pp"]), row)
    for row in read("matched_benchmarks", 2):
        score = benchmarks[row["model"], row["dataset"]]
        check(score == float(row["corub_miou_pct"]), row)
        diff = score - float(row["ce_lovasz_miou_pct"])
        check(rounded(diff) == float(row["delta_vs_ce_lovasz_pp"]), row)

    rows = read("table2_paired_endpoints", 27)
    by_key = {(r["seed"], r["objective"]): r for r in rows}
    check(len(by_key) == 27, "Duplicate endpoint key")
    expected = {
        "ce": (44.09, 0.27), "ce_lovasz": (44.42, 0.17),
        "ce_pair_ub": (45.28, 0.24), "uniform_ub": (45.35, 0.25),
        "uniform_same_mu": (45.12, 0.38), "corub_init_only": (44.67, 0.25),
        "corub_fixed_1_2": (45.69, 0.73), "corub_fixed_1_4": (45.58, 0.33),
        "corub_ub": (45.86, 0.45),
    }
    scores = {}
    for arm, summary in expected.items():
        values = [float(by_key[seed, arm]["miou_pct"]) for seed in SEEDS]
        scores[arm] = values
        check((rounded(mean(values)), rounded(stdev(values))) == summary, arm)
    for seed in SEEDS:
        full = by_key[seed, "corub_ub"]
        check(full["mu"] == by_key[seed, "uniform_same_mu"]["mu"], seed)
        for divisor in (2, 4):
            fixed = by_key[seed, f"corub_fixed_1_{divisor}"]
            initial = float(by_key[seed, "corub_init_only"]["mu"])
            check(math.isclose(float(fixed["mu"]), initial / divisor), fixed)
            same = fixed["mu"] == full["mu"]
            check(int(fixed["reused_corub_endpoint"]) == int(same), fixed)
            if same:
                check(fixed["miou_pct"] == full["miou_pct"], fixed)
    check(sum(int(r["reused_corub_endpoint"]) for r in rows) == 3, "Reuse flags")
    for arm in ("ce_lovasz", "uniform_same_mu", "corub_fixed_1_2"):
        delta = [a - b for a, b in zip(scores["corub_ub"], scores[arm])]
        print(f"CoRUB minus {arm}: {mean(delta):+.2f} pp (paired SD {stdev(delta):.2f})")
    other = {r["rule"]: r for r in read("table3_objectives", 7)}
    check(len(other) == 7 and {r["seed"] for r in other.values()} == {SEEDS[0]}, "Table 3")
    for rule, arm in (("reference", "ce_lovasz"), ("update_budgeting", "corub_ub")):
        check(float(other[rule]["miou_pct"]) == scores[arm][0], rule)


def calibration():
    fields = ("ref_backbone", "ref_head", "joint_backbone", "joint_head")
    keys = ("seed", "stage", "halvings")
    samples = defaultdict(list)
    for r in read("calibration_batches", 1728):
        samples[tuple(r[k] for k in keys)].append(r)
    grid = defaultdict(dict)
    for r in read("calibration_candidates", 54):
        key = tuple(r[k] for k in keys)
        batches = samples.pop(key)
        check(sorted(int(b["batch"]) for b in batches) == list(range(32)), key)
        seed, stage, index = key
        q = []
        for field in fields:
            if stage == "lambda" and field.startswith("joint"):
                check(not r["q95_" + field] and all(not b[field] for b in batches), key)
                continue
            values = [float(b[field]) for b in batches]
            check(all(math.isfinite(v) and v >= 0 for v in values), key)
            value = quantiles(values, n=100, method="inclusive")[94]
            check(math.isclose(value, float(r["q95_" + field]), rel_tol=1e-12), key)
            q.append(value)
        grid[seed, stage][int(index)] = (q, r)
    check(not samples, "Unmatched batches")
    displayed = {r["seed"]: r for r in read("table4_displacements", 3)}
    for i, seed in enumerate(SEEDS):
        selected = []
        for stage in ("lambda", "mu"):
            candidates = grid[seed, stage]
            check(set(candidates) == set(range(9)), (seed, stage))
            initial = float(candidates[0][1]["coefficient"])
            chosen = None
            for j in range(9):
                q, record = candidates[j]
                check(math.isclose(float(record["coefficient"]), initial / 2**j), record)
                limit = 0.10 if stage == "lambda" else 0.05
                passed = max(q[:2]) <= limit and max(q[2:], default=0) <= 0.10
                check(int(record["passes_default"]) == int(passed), record)
                if passed and chosen is None:
                    chosen = j
                    selected.extend(q)
                check(int(record["selected_default"]) == int(chosen == j), record)
            check(chosen == 0, (seed, stage))
        columns = [f"{pair}_{block}_pct" for pair in ("ce_base", "base_full", "ce_full")
                   for block in ("backbone", "head")]
        check([rounded(v * 100) for v in selected] ==
              [float(displayed[seed][k]) for k in columns], seed)
        choices = []
        for limit in (0.04, 0.05, 0.06):
            h = min(j for j, (q, _) in grid[seed, "mu"].items()
                    if max(q[:2]) <= limit and max(q[2:]) <= 0.10)
            choices.append(2**(-h))
        check(choices == [[0.5, 1, 1], [1, 1, 1], [0.5, 1, 1]][i], seed)
        print(f"16K seed {seed}, mu / initial at 4%, 5%, 6%: {choices}")


def diagnostics():
    groups = read("table5_frequency_groups", 4)
    count = sum(int(r["class_count"]) for r in groups)
    delta = sum(int(r["class_count"]) * float(r["delta_iou_pp"]) for r in groups)
    check(count == 150 and rounded(delta / count) == 1.44, "Table 5")
    for row in read("directional_errors", 2):
        diff = float(row["corub_error_pct"]) - float(row["ce_lovasz_error_pct"])
        check(rounded(diff) == float(row["delta_pp"]), row)
    costs = {r["objective"]: r for r in read("table6_step_cost", 4)}
    pair, base = costs["ce_pair"], costs["ce_lovasz"]
    saving = 1 - float(pair["median_step_s"]) / float(base["median_step_s"])
    memory = float(base["peak_allocated_gib"]) - float(pair["peak_allocated_gib"])
    check(rounded(saving * 100) == 49.25 and rounded(memory) == 4.69, "Table 6")
    print(f"CE + pair vs CE + Lovasz: {saving:.2%} less median step time, {memory:.2f} GiB less peak allocation")


if __name__ == "__main__":
    accuracy()
    calibration()
    diagnostics()
    print("All summary checks passed.")
