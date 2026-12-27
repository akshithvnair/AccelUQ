"""
mc_scenarios.py -- the 20 Monte Carlo scenarios for the peak-von-Mises study.

Each scenario gives mean (mu) values for a, b, xh, yh and a spread level. The
per-parameter sigma is

    sigma = spread * (1/3) * min(mu - lo, hi - mu)

so mu +- 3*sigma always stays inside the allowed range:
    a, b  in [1.0, 12.5]      xh, yh in [10.0, 40.0]
(the 50x50 plate; validate_geometry additionally enforces the 0.5 mm edge
clearance at sampling time, truncating any joint-invalid draw).

spread levels: wide = widest valid, default = moderate, tight = narrow.
"""

A_LO, A_HI = 1.0, 12.5
C_LO, C_HI = 10.0, 40.0
SPREAD = {"wide": 1.0, "default": 0.6, "tight": 0.3}

# (label, mu_a, mu_b, mu_xh, mu_yh, spread)
SCENARIOS = [
    ("best case (least L2, near-circular)",        8.20, 8.20, 13.95, 24.71, "default"),
    ("worst case (most L2, thin tall ellipse)",    1.06, 10.56, 14.96, 35.46, "default"),
    ("near-center small circle",                   2.00, 2.00, 25.0, 25.0, "wide"),
    ("near-center large circle",                   10.00, 10.00, 25.0, 25.0, "default"),
    ("near-center medium circle (widespread)",     6.75, 6.75, 25.0, 25.0, "wide"),
    ("wide flat ellipse: large a, small b",        11.00, 2.00, 25.0, 25.0, "default"),
    ("tall thin ellipse: small a, large b",        2.00, 11.00, 25.0, 25.0, "default"),
    ("close to LEFT boundary (large a)",           12.00, 4.00, 13.5, 25.0, "default"),
    ("close to RIGHT boundary (large a)",          12.00, 4.00, 36.5, 25.0, "default"),
    ("close to TOP boundary (large b)",            4.00, 12.00, 25.0, 36.5, "default"),
    ("close to BOTTOM boundary (large b)",         4.00, 12.00, 25.0, 13.5, "default"),
    ("top-right region, large hole",               10.00, 10.00, 34.0, 34.0, "default"),
    ("bottom-left region, large hole",             10.00, 10.00, 16.0, 16.0, "default"),
    ("small hole, upper-right",                    1.50, 1.50, 35.0, 35.0, "default"),
    ("small hole, lower-left",                     1.50, 1.50, 15.0, 15.0, "default"),
    ("off-center a>b (widespread)",                9.00, 4.00, 30.0, 20.0, "wide"),
    ("off-center b>a (widespread)",                4.00, 9.00, 20.0, 30.0, "wide"),
    ("very widespread medium ellipse",             6.00, 6.00, 25.0, 25.0, "wide"),
    ("very tight medium ellipse",                  6.00, 6.00, 25.0, 25.0, "tight"),
    ("near-circular large, off-center",            9.00, 9.00, 18.0, 30.0, "default"),
]


def sigma(mu, lo, hi, spread):
    return SPREAD[spread] * (1.0 / 3.0) * min(mu - lo, hi - mu)


def scenario_dist(sc):
    """Return {a,b,x,y: {mean, std}} for one scenario tuple."""
    label, ma, mb, mx, my, sp = sc
    return {
        "a": {"mean": ma, "std": sigma(ma, A_LO, A_HI, sp)},
        "b": {"mean": mb, "std": sigma(mb, A_LO, A_HI, sp)},
        "x": {"mean": mx, "std": sigma(mx, C_LO, C_HI, sp)},
        "y": {"mean": my, "std": sigma(my, C_LO, C_HI, sp)},
    }


def _in_range(mu, s, lo, hi):
    return (mu - 3 * s) >= lo - 1e-9 and (mu + 3 * s) <= hi + 1e-9


if __name__ == "__main__":
    print(f"{'#':>2}  {'label':<42} {'spread':<8} "
          f"{'a (mu,sd)':<14} {'b (mu,sd)':<14} {'xh (mu,sd)':<15} {'yh (mu,sd)':<15} ok")
    for i, sc in enumerate(SCENARIOS, 1):
        d = scenario_dist(sc)
        label, ma, mb, mx, my, sp = sc
        ok = all([_in_range(d["a"]["mean"], d["a"]["std"], A_LO, A_HI),
                  _in_range(d["b"]["mean"], d["b"]["std"], A_LO, A_HI),
                  _in_range(d["x"]["mean"], d["x"]["std"], C_LO, C_HI),
                  _in_range(d["y"]["mean"], d["y"]["std"], C_LO, C_HI)])
        print(f"{i:>2}  {label:<42} {sp:<8} "
              f"{ma:5.2f},{d['a']['std']:4.2f}   "
              f"{mb:5.2f},{d['b']['std']:4.2f}   "
              f"{mx:5.2f},{d['x']['std']:4.2f}    "
              f"{my:5.2f},{d['y']['std']:4.2f}    {'Y' if ok else 'N'}")
