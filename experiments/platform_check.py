"""Do seeded runs match across machines? The V5 re-run (2026-10-29 and 30) ran every
experiment on the server (x86 Linux), and the Mac (Apple M5, arm64) ran `controllers`,
`misspecification` and people 96-127 of `controller_full` and `controller_all` again with
the same code. The Mac's runs are in results/platform_check/. This prints, per arm, the
share of runs whose simulation produced the same data on both machines (the same counts of
decisions, the same reward and time away), and among those, how far the fits differ.

README: "Reproducing every result". No simulation; reads saved results only.

    python -m experiments.platform_check
"""
import pandas as pd

from .common import RESULTS

CHECK = RESULTS / "platform_check"
PAIRS = [  # (name, server file, Mac file, key)
    ("controllers", "controllers/runs.csv", "controllers_runs.csv",
     ["f_true", "k_true", "seed", "arm"]),
    ("misspecification", "misspecification/runs.csv", "misspecification_runs.csv",
     ["part", "factor", "level", "f_true", "k_true", "rep"]),
    ("controller_full", "controller_full/runs_server.csv", "controller_full_runs_mac.csv",
     ["arm", "person"]),
    ("controller_full", "controller_full/runs_server_base.csv", "controller_full_runs_mac_base.csv",
     ["arm", "person"]),
    ("controller_full", "controller_full/runs_server_four.csv", "controller_full_runs_mac_four.csv",
     ["arm", "person"]),
    ("controller_full", "controller_full/runs_server_end.csv", "controller_full_runs_mac_end.csv",
     ["arm", "person"]),
    ("controller_all", "controller_all/runs_server.csv", "controller_all_runs_mac.csv",
     ["arm", "person"]),
]
# What the simulation produced, as against what was fitted to it.
DATA = {"reward", "away", "decisions", "redos", "end_redos", "sets", "redo_prompts", "undecided",
        "rows", "rows_100", "rows_200", "rows_300", "starts", "go", "p_go", "pressured"}


def same(a, b, tol):
    return ((a - b).abs() <= tol) | (a.isna() & b.isna())


def main():
    print("== Mac against server, the same code and seeds ==")
    for name, server, mac, key in PAIRS:
        m = pd.read_csv(RESULTS / server).merge(pd.read_csv(CHECK / mac), on=key,
                                                suffixes=("_s", "_m"))
        cols = [c[:-2] for c in m.columns if c.endswith("_s") and c[:-2] + "_m" in m
                and pd.api.types.is_numeric_dtype(m[c])]
        data = [c for c in cols if c in DATA]
        fits = [c for c in cols if c not in DATA]
        match = pd.concat([same(m[c + "_s"], m[c + "_m"], 1e-9) for c in data], axis=1).all(axis=1)
        group = m["part"] + " " + m["factor"] if name == "misspecification" else m["arm"]
        for g in sorted(group.unique()):
            r, ok = m[group == g], match[group == g]
            fit = (r[ok][[c + "_s" for c in fits]].to_numpy() - r[ok][[c + "_m" for c in fits]].to_numpy())
            worst = float(pd.DataFrame(fit).abs().max().max()) if ok.any() else float("nan")
            print(f"{name:>16} {g:>16}: same data in {ok.sum():2d} of {len(r)} runs; "
                  f"largest fit difference among those {worst:.1e}")


if __name__ == "__main__":
    main()
