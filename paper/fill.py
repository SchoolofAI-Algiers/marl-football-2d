"""Fill @@KEY@@ markers in *.in.tex with numbers computed from runs/ (held-out eval CSVs and training logs)."""
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl.analysis.curves import load  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DT = 0.1


def rows(algo, best=False):
    out = {}
    for path in sorted(glob.glob(f"{ROOT}/runs/final_eval_*.csv")):
        if "ablation" in path or ("best" in path) != best:
            continue
        for r in csv.DictReader(open(path)):
            if r["algo"] == algo and "/final_s" in r["run"]:
                out[r["run"]] = r
    return [out[k] for k in sorted(out)]


def steps_to(run, level=0.8):
    s, v = load(run, "eval/success_rate")
    m = np.convolve(v, np.ones(3) / 3, mode="valid")
    idx = np.flatnonzero(m >= level)
    return s[1:-1][idx[0]] if len(idx) else np.inf


def fmt_steps(x):
    return "never" if not np.isfinite(x) else (f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}k")


def stats(algo):
    rs = rows(algo)
    succ = np.array([float(r["success_rate"]) for r in rs]) * 100
    goal_t = np.array([float(r["goal_length"]) for r in rs if r["goal_length"] != "nan"]) * DT
    s80 = [steps_to(f"{ROOT}/{r['run']}") for r in rs]
    per_seed = "/".join(f"{x:.0f}" for x in succ)
    best = np.array([float(r["success_rate"]) for r in rows(algo, best=True)]) * 100
    n_reached = sum(np.isfinite(s80))
    med = np.median([x for x in s80 if np.isfinite(x)]) if n_reached else np.inf
    return {
        "": f"{succ.mean():.1f}$\\pm${succ.std(ddof=1):.1f}\\% {{\\scriptsize[{per_seed}]}}",
        "T": f"{goal_t.mean():.1f}\\,s",
        "80": f"{fmt_steps(med)} ({n_reached}/{len(s80)})" if n_reached else f"-- (0/{len(s80)})",
        "A": f"{succ.mean():.0f}\\%",
        "B": f"{best.mean():.1f}\\%" if len(best) == len(succ) else "@@MISSING@@",
        "succ": succ,
    }


def main():
    values = {}
    for algo in ("ppo", "sac", "ddpg"):
        st = stats(algo)
        for k in ("", "T", "80", "A", "B"):
            values[f"{algo.upper()}{k}"] = st[k]
        print(algo, st[""], st["T"], st["80"])
    ddpg = stats("ddpg")["succ"]
    values["DDPGA_FINAL"] = f"{ddpg.mean():.0f}\\%"
    values["DDPGA"] = (f"{ddpg.mean():.0f}\\% held-out on average over {len(ddpg)} seeds, {values['DDPGB']} with "
                       f"validation-selected checkpoints; {(ddpg >= 50).sum()} of {len(ddpg)} final policies exceed 50\\%")
    results = f"{HERE}/results_text.tex"
    results = open(results).read().strip() if os.path.exists(results) else "@@RESULTSTEXT@@"
    for name in ("main", "body"):
        text = open(f"{HERE}/{name}.in.tex").read().replace("@@RESULTSTEXT@@", results)
        for k, v in values.items():
            text = text.replace(f"@@{k}@@", v)
        open(f"{HERE}/{name}.tex", "w").write(text)
        left = sorted(set(t for t in text.split("@@")[1::2]))
        if left:
            print("unfilled in", name, left)


if __name__ == "__main__":
    main()
