"""
aggregate_mc.py -- collect the 20 per-scenario vm_compare summaries into one CSV
and a few overview plots (mu_error, sigma_error, KL across scenarios).

Reads runs/scnNN/infer/vm_compare_summary.json for every scenario in
mc_scenarios.py (skipping any not yet finished) and writes
runs/mc_summary/mc_scenarios_summary.csv plus bar charts.

    python aggregate_mc.py
"""

import argparse
import csv
import json
from pathlib import Path

import mc_scenarios as S

HERE = Path(__file__).resolve().parent
FIELDS = ["scenario", "label", "n_samples",
          "mu_ansys", "sigma_ansys", "mu_gaot", "sigma_gaot",
          "mu_error", "sigma_error", "mu_error_pct", "sigma_error_pct",
          "kl_ansys_gaot", "kl_gaot_ansys", "kl_symmetric"]


def collect():
    rows = []
    for i, sc in enumerate(S.SCENARIOS, 1):
        p = HERE / "runs" / f"scn{i:02d}" / "infer" / "vm_compare_summary.json"
        if not p.exists():
            print(f"[skip] scenario {i}: no summary yet")
            continue
        with open(p) as f:
            d = json.load(f)
        rows.append({
            "scenario": i, "label": sc[0], "n_samples": d["n_samples"],
            "mu_ansys": d["ansys"]["mean"], "sigma_ansys": d["ansys"]["std"],
            "mu_gaot": d["gaot"]["mean"], "sigma_gaot": d["gaot"]["std"],
            "mu_error": d["error"]["mean_abs"], "sigma_error": d["error"]["std_abs"],
            "mu_error_pct": d["error"]["mean_pct_of_ansys"],
            "sigma_error_pct": d["error"]["std_pct_of_ansys"],
            "kl_ansys_gaot": d["kl_divergence_nats"]["ansys_||_gaot"],
            "kl_gaot_ansys": d["kl_divergence_nats"]["gaot_||_ansys"],
            "kl_symmetric": d["kl_divergence_nats"]["symmetric_avg"],
        })
    return rows


def bar(rows, key, ylabel, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{r['scenario']}" for r in rows]
    vals = [r[key] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(labels, vals, color="#4C78A8")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("scenario #"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE / "runs" / "mc_summary"))
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    rows = collect()
    if not rows:
        raise SystemExit("no finished scenarios found")

    csv_path = out / "mc_scenarios_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path} ({len(rows)} scenarios)")

    bar(rows, "mu_error", "mu_error (GAOT - Ansys) [MPa]",
        "Error in mean peak von Mises, per scenario", out / "mu_error_by_scenario.png")
    bar(rows, "sigma_error", "sigma_error (GAOT - Ansys) [MPa]",
        "Error in std of peak von Mises, per scenario", out / "sigma_error_by_scenario.png")
    bar(rows, "kl_symmetric", "symmetric KL [nats]",
        "PDF error (symmetric KL), per scenario", out / "kl_by_scenario.png")
    print(f"saved overview bar charts -> {out}")
    print("\nscenario summary:")
    for r in rows:
        print(f"  {r['scenario']:>2} {r['label'][:38]:<38} "
              f"mu_err={r['mu_error']:+7.2f}  sd_err={r['sigma_error']:+7.2f}  "
              f"KL={r['kl_symmetric']:.4f}")


if __name__ == "__main__":
    main()
