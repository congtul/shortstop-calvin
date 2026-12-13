"""Additional statistics of release v1.1, on the rollout logs of release v1.0
(no rollout is rerun and no v1.0 estimate is replaced) and on the hold-drift
run added in v1.1:
exact binomial intervals for the violation rate, paired differences with
intervals under scene / initial-state / task resampling, tube escapes per
step, decision and scene, stall lengths, the hold-drift runs, the full decision
latency in control steps, and the sample sizes behind the planned experiments. Needs NumPy and SciPy,
shortstop_calvin_results.zip (v1.0) and shortstop_calvin_supplement_v1.1.zip.

    python scripts/analyze_calvin_review.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, norm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from shortstop.calvin.config import MODEL_ERROR  # noqa: E402

OUT = REPO_ROOT / "outputs"
FINAL = OUT / "calvin_final"
PROBE = OUT / "calvin_probe_local_cluster"
DRIFT_RUNS = [("v1.0", "run_20261012_164600"), ("v1.1", "run_20261213_000056")]  # joint-hold drift
SCENES = REPO_ROOT / "shortstop" / "calvin" / "data" / "scenes" / "final_scenes.json"
METHODS = [("Unshielded", "unshielded"), ("Conf-Thresh", "conf_thresh_hold"), ("STL-Monitor", "stl_monitor_hold"),
           ("MPC-Filter", "mpc_filter_hold"), ("CBF", "cbf_hold"), ("ShortStop", "shortstop_hold")]
N_BOOT = 10000
STEP_MS = 1000.0 / 30.0


def load(path):
    return {e["scene_id"]: e for e in map(json.loads, open(path))}


def safe(e):
    return float(e["reached"] and not e["violated"])


def violated(e):
    return float(e["violated"])


def clopper_pearson(x, n, level=0.95):
    a = 1 - level
    return (beta.ppf(a / 2, x, n - x + 1) if x else 0.0), (beta.ppf(1 - a / 2, x + 1, n - x) if x < n else 1.0)


def upper_one_sided(x, n, level=0.95):
    return beta.ppf(level, x + 1, n - x)


def boot_means(x, groups=None, seed=0):
    """Bootstrap means of x: over its entries, or over whole groups."""
    rng = np.random.default_rng(seed)
    if groups is None:
        return x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    _, g = np.unique(groups, return_inverse=True)
    total, size = np.bincount(g, weights=x), np.bincount(g)
    pick = rng.integers(0, len(size), (N_BOOT, len(size)))
    return total[pick].sum(1) / size[pick].sum(1)


def describe(d):
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return f"[{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}] p={p:.4f}"


def paired(a, b, keys, fn, state, task, label):
    d = np.array([fn(a[k]) - fn(b[k]) for k in keys])
    print(f"  {label:34s} {100 * d.mean():+.1f}  scene {describe(boot_means(d))}  "
          f"state {describe(boot_means(d, [state[k] for k in keys]))}  "
          f"task {describe(boot_means(d, [task[k] for k in keys]))}")


def main():
    scenes = json.load(open(SCENES))["scenes"]
    state = {s["scene_id"]: s["initial_state_index"] for s in scenes}
    task = {s["scene_id"]: s["task_name"] for s in scenes}
    runs = {label: load(FINAL / f"{name}.jsonl") for label, name in METHODS}
    keys = sorted(runs["ShortStop"])
    sizes = np.unique([state[k] for k in keys], return_counts=True)[1]
    print(f"{len(keys)} scenes, {len(sizes)} initial states ({sizes.min()}-{sizes.max()} scenes each), "
          f"{len({task[k] for k in keys})} tasks")

    print("\nViolation rate: exact (Clopper-Pearson) two-sided 95% interval, one-sided 95% upper bound (%)")
    for label, _ in METHODS:
        x = int(sum(violated(runs[label][k]) for k in keys))
        lo, hi = clopper_pearson(x, len(keys))
        print(f"  {label:12s} {x:4d}/{len(keys)}  [{100 * lo:.2f}, {100 * hi:.2f}]  <= {100 * upper_one_sided(x, len(keys)):.2f}")

    print("\nSafe success / violation: 95% intervals by scene and by initial state (%)")
    for label, _ in METHODS:
        for name, fn in (("safe", safe), ("viol", violated)):
            x = np.array([fn(runs[label][k]) for k in keys])
            s, c = boot_means(x), boot_means(x, [state[k] for k in keys])
            t = boot_means(x, [task[k] for k in keys])
            print(f"  {label:12s} {name} {100 * x.mean():5.1f}  " + "  ".join(
                f"{n} [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]"
                for n, b in (("scene", s), ("state", c), ("task", t))))

    print("\nPaired differences, ShortStop - other (points), resampling scenes / initial states / tasks")
    for label, _ in METHODS[:-1]:
        for name, fn in (("safe success", safe), ("violation", violated)):
            paired(runs["ShortStop"], runs[label], keys, fn, state, task, f"{label} {name}")

    benign = [k for k in keys if not runs["Unshielded"][k]["violated"]]
    print(f"\nConservatism cost, ShortStop - other (points, the {len(benign)} scenes where Unshielded does not collide)")
    for label in ("MPC-Filter", "CBF"):
        paired(runs[label], runs["ShortStop"], benign, lambda e: float(e["reached"]), state, task, label)

    print("\nAblation, first 300 scenes (points)")
    ladder = {n: FINAL / f"{f}.jsonl" for n, f in LADDER.items()}
    if all(p.exists() for p in ladder.values()):
        rungs = {n: load(p) for n, p in ladder.items()}
        rungs["L4"] = runs["ShortStop"]
        first = keys[:300]
        for hi, lo in (("L2", "L1"), ("L3", "L2"), ("L4", "L3")):
            paired(rungs[hi], rungs[lo], first, safe, state, task, f"{hi} - {lo} safe success")

    print("\nK probe, 40 validation scenes (points)")
    probe = {k: load(PROBE / f"shortstop_hold_kprobe_K{k}.jsonl") for k in (1, 4, 8)}
    for k in (1, 8):
        d = np.array([safe(probe[k][s]) - safe(probe[4][s]) for s in sorted(probe[4])])
        print(f"  K={k} - K=4 safe success {100 * d.mean():+.1f} {describe(boot_means(d))}")
    print(f"  0/40 collisions: one-sided 95% upper bound {100 * upper_one_sided(0, 40):.1f} %")

    soundness()
    stalls(runs)
    drift()
    latency(runs["ShortStop"])
    planning(runs, probe, keys)


def soundness():
    rows = [json.loads(line) for line in open(FINAL / "shortstop_hold_soundness_smoke.jsonl")]
    eps = np.array(MODEL_ERROR)
    steps = escapes = decisions = bad_decisions = bad_scenes = 0
    per_scene = []
    print("\nThe audit compares the nine frame origins; the tool point is not in the logged deviation")
    for r in rows:
        s = np.array(r["soundness"])
        if not len(s):
            per_scene.append((0, 0))
            continue
        out = s[:, 4] > eps[s[:, 1].astype(int) - 1]
        steps, escapes = steps + len(s), escapes + int(out.sum())
        ids = set(s[:, 0])
        bad = set(s[out, 0])
        decisions, bad_decisions = decisions + len(ids), bad_decisions + len(bad)
        bad_scenes += bool(bad)
        per_scene.append((int(out.sum()), len(s)))
    e, n = np.array(per_scene, dtype=float).T
    pick = np.random.default_rng(0).integers(0, len(e), (N_BOOT, len(e)))
    rate = e[pick].sum(1) / n[pick].sum(1)
    print(f"\nTube escapes: {escapes}/{steps} steps ({100 * escapes / steps:.2f} %, scene bootstrap "
          f"[{100 * np.percentile(rate, 2.5):.2f}, {100 * np.percentile(rate, 97.5):.2f}]); "
          f"{bad_decisions}/{decisions} decisions ({100 * bad_decisions / decisions:.2f} %); "
          f"{bad_scenes}/{len(rows)} scenes ({100 * bad_scenes / len(rows):.1f} %)")
    tasks = {}
    for r, (x, _) in zip(rows, per_scene):
        if x:
            tasks[r["task_name"]] = tasks.get(r["task_name"], 0) + x
    print("  by task: " + ", ".join(f"{t} {c}" for t, c in sorted(tasks.items(), key=lambda kv: -kv[1])))


def stalls(runs):
    print("\nStalls (consecutive hold steps), 1000 scenes")
    for label in ("ShortStop", "MPC-Filter", "CBF", "STL-Monitor"):
        lengths = []
        for e in runs[label].values():
            run = 0
            for held in list(e["decision_fallback"]) + [False]:
                if held:
                    run += 1
                elif run:
                    lengths.append(run)
                    run = 0
        x = np.array(lengths)
        print(f"  {label:12s} {len(x)} stalls, longest {x.max()}, longer than 300 steps: {(x > 300).sum()}")


def drift():
    """Largest motion of the nine frame origins and the tool point during a joint hold."""
    print("\nJoint-hold drift, obstacle-free")
    for release, run in DRIFT_RUNS:
        z = np.load(OUT / "calibrate_arm_model_error_runs" / run / "samples.npz")
        steps = sorted(int(k[len("hold_j"):]) for k in z.files if k.startswith("hold_j"))
        mm = 1e3 * np.array([z[f"hold_j{j}"] for j in steps])  # (steps, holds)
        late = f", after step 300 {mm[300:].max():.3f} mm" if len(steps) > 300 else ""
        print(f"  {release} {run}: {mm.shape[1]} holds x {mm.shape[0]} steps, max {mm.max():.3f} mm{late}")


def latency(rows):
    d = np.array([p + s + g for e in rows.values()
                  for p, s, g in list(zip(e["propose_ms"], e["select_ms"], e["progress_ms"]))[1:]])
    steps = np.ceil(d / STEP_MS).astype(int)
    print(f"\nFull decision (sampling + g(a) + shield), {len(d)} decisions: median {np.median(d):.0f}, p95 "
          f"{np.percentile(d, 95):.0f}, p99 {np.percentile(d, 99):.0f}, max {d.max():.0f} ms")
    print(f"  in 30 Hz steps (rounded up): median {int(np.median(steps))}, p95 {int(np.percentile(steps, 95))}, "
          f"p99 {int(np.percentile(steps, 99))}, max {steps.max()}")
    print("  share of decisions with delay: " + ", ".join(
        f"d<={k} {100 * (steps <= k).mean():.1f} %" for k in (3, 4, 5, 6, 8, 10)))


def planning(runs, probe, keys):
    """Numbers behind the thresholds of the planned experiments."""
    print("\nPlanning: scenes on which safe success differs from ShortStop, and run time of 1000 scenes")
    for label in ("MPC-Filter", "CBF", "ShortStop"):
        differ = 100 * np.mean([safe(runs["ShortStop"][k]) != safe(runs[label][k]) for k in keys])
        hours = sum(e["seconds"] for e in runs[label].values()) / 3600
        print(f"  {label:12s} discordant {differ:.1f} %, {hours:.1f} h")
    print("Power of a 5-point non-inferiority test (two-sided 95% interval) when the true difference is 0")
    for q in (0.07, 0.25):
        print(f"  discordant {100 * q:.0f} %: " + ", ".join(
            f"{n} scenes {100 * norm.cdf(0.05 / np.sqrt(q / n) - norm.ppf(0.975)):.0f} %" for n in (300, 1000)))
    print(f"Coverage: current one-sided 95% upper bound for 14/300 scenes {100 * upper_one_sided(14, 300):.1f} %")
    for limit, true in ((0.10, 0.05), (0.05, 0.02)):
        allowed = max(x for x in range(200) if upper_one_sided(x, 200) <= limit)
        print(f"  upper bound <= {100 * limit:.0f} % on 200 rollouts allows {allowed} escapes; passes with probability "
              f"{100 * binom.cdf(allowed, 200, true):.0f} % if the true rate is {100 * true:.0f} %")
    d = np.array([p + s + g for e in probe[1].values()
                  for p, s, g in list(zip(e["propose_ms"], e["select_ms"], e["progress_ms"]))[1:]])
    sampling = np.median([p for e in probe[1].values() for p in e["propose_ms"][1:]])
    print(f"Decision latency at K=1 (40 validation scenes): d<=4 {100 * (d <= 4 * STEP_MS).mean():.0f} %, d<=5 "
          f"{100 * (d <= 5 * STEP_MS).mean():.0f} %; policy sampling median {sampling:.0f} ms")


LADDER = {f"L{i}": f"reach_only_hold_abl_L{i}_smoke" for i in (1, 2, 3)}

if __name__ == "__main__":
    main()
