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


def rows(algo):
    out = {}
    for path in glob.glob(f"{ROOT}/runs/final_eval_*.csv"):
        if "ablation" in path or "best" in path:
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
    n_reached = sum(np.isfinite(s80))
    med = np.median(s80) if n_reached > len(s80) / 2 else np.inf
    return {
        "": f"{succ.mean():.1f}$\\pm${succ.std(ddof=1):.1f}\\% {{\\scriptsize[{per_seed}]}}",
        "T": f"{goal_t.mean():.1f}\\,s",
        "80": f"{fmt_steps(med)} ({n_reached}/{len(s80)})",
        "A": f"{succ.mean():.0f}\\%",
        "succ": succ,
    }


def main():
    values = {}
    for algo in ("ppo", "sac", "ddpg"):
        st = stats(algo)
        for k in ("", "T", "80", "A"):
            values[f"{algo.upper()}{k}"] = st[k]
        print(algo, st[""], st["T"], st["80"])
    ddpg = stats("ddpg")["succ"]
    good = (ddpg >= 50).sum()
    values["DDPGA"] = f"{ddpg.mean():.0f}\\% on average, {good} of {len(ddpg)} seeds above 50\\%"
    values["RESULTSTEXT"] = open(f"{HERE}/results_text.tex").read().strip() if os.path.exists(f"{HERE}/results_text.tex") else "@@RESULTSTEXT@@"
    for name in ("main", "body"):
        text = open(f"{HERE}/{name}.in.tex").read()
        for k, v in values.items():
            text = text.replace(f"@@{k}@@", v)
        open(f"{HERE}/{name}.tex", "w").write(text)
        left = sorted(set(t for t in text.split("@@")[1::2]))
        if left:
            print("unfilled in", name, left)


if __name__ == "__main__":
    main()
