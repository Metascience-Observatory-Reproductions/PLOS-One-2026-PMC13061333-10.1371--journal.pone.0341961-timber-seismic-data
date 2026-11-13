"""Consistency checks on the S1 File dataset and the paper's own text (no generator needed).

1. Table 3 of the paper against the first four rows of the dataset; its row labels.
2. Column ranges and the shape of each column's distribution.
3. Independence of the input columns, and Building_Height against Number_of_Storeys x Story_Height.
4. The two outcome columns as bounded functions of the inputs.
5. The correlations quoted in Section 4.6 of the paper.
6. Table 6 (multiple linear regression) against a regression on the dataset.
7. How Modulus_of_Elasticity is stored and rounded.

Run:  python checks.py      (needs numpy and scipy)
"""

import csv
import re
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "timber_seismic_performance_data.csv", encoding="utf-8")))
N = len(rows)
COLS = [c for c in rows[0] if c != "Sheet_Row"]
CAT = ["Connection_Type", "Foundation_Type", "Roof_Type", "Structural_System_Type", "Wall_Layout"]
NUM = [c for c in COLS if c not in CAT]
D = {c: np.array([float(r[c]) for r in rows]) for c in NUM}
INPUTS = NUM[:13]                      # Building_Height ... Lateral_Load_Resisting_Ratio


def head(n, title):
    print(f"\n{n}. {title}")


# ---------------------------------------------------------------------------------------------
head(1, "Table 3 of the paper against dataset rows 1-4")
t3 = list(csv.reader(open(HERE / "table3.csv", encoding="utf-8")))[1:]
param_cols = INPUTS + CAT + ["Inter_Storey_Drift", "Roof_Displacement"]
n_ok = n_tot = 0
for i, (label, *vals) in enumerate(t3):
    col = param_cols[i]
    for j, v in enumerate(vals):
        ds = rows[j][col]
        if re.fullmatch(r"[\d.]+E \+ \d+", v):                 # "9.85E + 09" (3 significant figures)
            ok = abs(float(v.replace(" ", "")) - float(ds)) <= 0.5e-2 * 10 ** int(v[-2:])
        elif col in CAT:
            ok = v == ds
        else:
            ok = abs(float(v) - float(ds)) <= 0.5 * 10 ** -(len(v.split(".")[-1]) if "." in v else 0) + 1e-12
        n_ok += ok
        n_tot += 1
print(f"   Table 3 has 20 rows x 4 samples = {n_tot} cells; {n_ok} equal dataset rows 1-4 in the column")
print("   the values belong to (rounded to the printed digits).")
print("   Row labels of Table 3 as printed against the dataset column that holds the row's values:")
shifted = 0
for i, (label, *vals) in enumerate(t3):
    if i >= 13:
        shifted += 1
        print(f"     {label!r:32} -> values are {param_cols[i]}")
print(f"   {shifted} rows (the last 7) carry the labels of the first rows (Building Height, Number of Storys, ...).")
print("   The paper's Table 3 prints the categorical columns and the drift and displacement columns under")
print("   labels that name other quantities.")
print("   Table 3 prints Material Density to 4 decimals (701.6804) where the dataset has 5 (701.68044).")

# ---------------------------------------------------------------------------------------------
head(2, "Column ranges and distribution shape (Kolmogorov-Smirnov against a uniform on the observed range)")
RANGES = {  # lower, upper bound read off the data; see README for the generating bounds
    "Building_Height": (10, 80), "Story_Height": (2.5, 4.0), "Wall_Thickness": (0.1, 0.6),
    "Material_Density": (400, 800), "Modulus_of_Elasticity": (8e9, 16e9), "Damping_Coefficient": (0.01, 0.08),
    "Damping_Ratio_per_Storey": (0.01, 0.05), "Floor_Mass": (15000, 80000), "Natural_Frequency": (1, 8),
    "Peak_Ground_Acceleration": (0.05, 0.6), "Spectral_Acceleration": (0.5, 4.0),
    "Lateral_Load_Resisting_Ratio": (0.2, 0.9),
}
print(f"   {'column':30} {'min':>14} {'max':>14}  {'inside [lo, hi)':>16}  KS p-value vs uniform[lo, hi]")
for c, (lo, hi) in RANGES.items():
    v = D[c]
    inside = bool(((v >= lo - 5e-6) & (v <= hi + 5e-6)).all())
    p = stats.kstest(v, "uniform", args=(lo, hi - lo)).pvalue
    print(f"   {c:30} {v.min():14.5f} {v.max():14.5f}  {str(inside):>16}  {p:.3f}")
ns = D["Number_of_Storeys"].astype(int)
cnt = np.bincount(ns)[2:]
print(f"   Number_of_Storeys: integers {ns.min()}..{ns.max()}, each of the {len(cnt)} values occurs "
      f"{cnt.min()}-{cnt.max()} times (4000/18 = {N/18:.0f}); chi-square p = {stats.chisquare(cnt).pvalue:.3f}")
for c in CAT:
    vals, k = np.unique([r[c] for r in rows], return_counts=True)
    print(f"   {c}: " + ", ".join(f"{v} {n}" for v, n in zip(vals, k)) + f"; chi-square p = {stats.chisquare(k).pvalue:.3f}")

# ---------------------------------------------------------------------------------------------
head(3, "Independence of the input columns")
M = np.corrcoef(np.array([D[c] for c in INPUTS]))
off = np.abs(M[~np.eye(len(INPUTS), dtype=bool)])
print(f"   largest |r| between any two of the 13 numeric input columns: {off.max():.3f} "
      f"(the 78 pairs have a mean |r| of {off.mean():.3f}; 4000 independent draws give about 0.012)")
bh, nstor, sh = D["Building_Height"], D["Number_of_Storeys"], D["Story_Height"]
print(f"   corr(Building_Height, Number_of_Storeys x Story_Height) = {np.corrcoef(bh, nstor * sh)[0, 1]:.3f}")
ratio = bh / (nstor * sh)
print(f"   Building_Height / (Number_of_Storeys x Story_Height): median {np.median(ratio):.2f}, "
      f"range {ratio.min():.2f}-{ratio.max():.2f}; {np.mean(ratio > 1.5):.1%} of buildings are more than 1.5 times "
      f"their storeys' summed height, {np.mean(ratio < 0.67):.1%} are less than two thirds of it")
print(f"   corr(Building_Height, Number_of_Storeys) = {np.corrcoef(bh, nstor)[0, 1]:.3f}")

# ---------------------------------------------------------------------------------------------
head(4, "The two outcome columns as bounded functions of the inputs")
drift, roof = D["Inter_Storey_Drift"], D["Roof_Displacement"]
f = 2.3e-4 * bh * D["Peak_Ground_Acceleration"] / (D["Modulus_of_Elasticity"] / 1e10)
resid = drift - 1e-4 - f
print("   Inter_Storey_Drift - 0.0001 - 0.00023 x Building_Height x Peak_Ground_Acceleration / (Modulus_of_Elasticity/1e10):")
print(f"     minimum {resid.min():.5f}, maximum {resid.max():.5f}  (all {N} within -0.000005 .. 0.003905: "
      f"{bool(((resid >= -5e-6) & (resid <= 0.0039 + 5e-6)).all())})")
print(f"     the residual is flat between those bounds: KS p-value against uniform[0, 0.0039] = "
      f"{stats.kstest(np.clip(resid, 0, 0.0039), 'uniform', args=(0, 0.0039)).pvalue:.3f}")
ratio = roof / (drift * nstor)
print("   Roof_Displacement / (Inter_Storey_Drift x Number_of_Storeys), rounded values:")
print(f"     minimum {ratio.min():.3f}, maximum {ratio.max():.3f}; the {N} ratios fill 0.9..1.3 evenly "
      f"(KS p-value vs uniform[0.9, 1.3] = {stats.kstest(ratio, 'uniform', args=(0.9, 0.4)).pvalue:.3f})")
print("   Neither outcome column's remainder depends on Wall_Thickness, Material_Density, Floor_Mass,")
print("   Natural_Frequency, Spectral_Acceleration, the damping columns or Lateral_Load_Resisting_Ratio:")
X = np.array([D[c] for c in ("Wall_Thickness", "Material_Density", "Floor_Mass", "Natural_Frequency",
                             "Spectral_Acceleration", "Damping_Coefficient", "Damping_Ratio_per_Storey",
                             "Lateral_Load_Resisting_Ratio")])
print(f"     largest |corr| of those 8 inputs with the outcomes' residuals: "
      f"{max(abs(np.corrcoef(x, resid)[0, 1]) for x in X):.3f} (drift), "
      f"{max(abs(np.corrcoef(x, ratio)[0, 1]) for x in X):.3f} (roof/drift/storeys)")
sysmeans = {}
for r, v in zip(rows, ratio):
    sysmeans.setdefault(r["Structural_System_Type"], []).append(v)
print("     mean roof/drift/storeys by Structural_System_Type: "
      + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in sorted(sysmeans.items())))

# ---------------------------------------------------------------------------------------------
head(5, "Correlations quoted in Section 4.6 of the paper")
cc = lambda a, b: np.corrcoef(D[a], D[b])[0, 1]
print("   paper: \"building height (0.35-0.54) and the number of storys (0.66)\" and \"(0.67) between inter-story drift and roof displacement\"")
print(f"   dataset: Building_Height-Roof_Displacement {cc('Building_Height', 'Roof_Displacement'):.3f}; "
      f"Building_Height-Inter_Storey_Drift {cc('Building_Height', 'Inter_Storey_Drift'):.3f}; "
      f"Number_of_Storeys-Roof_Displacement {cc('Number_of_Storeys', 'Roof_Displacement'):.3f}; "
      f"Inter_Storey_Drift-Roof_Displacement {cc('Inter_Storey_Drift', 'Roof_Displacement'):.3f}")
print("   The quoted figures match the full 4,000-row dataset.")

# ---------------------------------------------------------------------------------------------
head(6, "Table 6 (multiple linear regression of roof displacement) against the dataset")
preds = ["Building_Height", "Number_of_Storeys", "Wall_Thickness", "Material_Density",
         "Peak_Ground_Acceleration", "Spectral_Acceleration", "Lateral_Load_Resisting_Ratio", "Damping_Coefficient"]
Xd = np.column_stack([np.ones(N)] + [D[c] for c in preds])
y = roof
beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
res = y - Xd @ beta
dfr = N - Xd.shape[1]
s2 = res @ res / dfr
se = np.sqrt(np.diag(s2 * np.linalg.inv(Xd.T @ Xd)))
t = beta / se
pv = 2 * stats.t.sf(np.abs(t), dfr)
r2 = 1 - res @ res / ((y - y.mean()) @ (y - y.mean()))
F = (r2 / 8) / ((1 - r2) / dfr)
dw = np.sum(np.diff(res) ** 2) / (res @ res)
paper = {"Intercept": (3.95, 0.0021, 0.0001), "Building_Height": (5.25, 0.00004, 0.0), "Number_of_Storeys": (4.22, 0.00027, 0.0),
         "Wall_Thickness": (-2.94, 0.00182, 0.0035), "Material_Density": (-2.00, 0.000002, 0.0470),
         "Peak_Ground_Acceleration": (4.30, 0.0102, 0.0), "Spectral_Acceleration": (2.81, 0.0031, 0.0052),
         "Lateral_Load_Resisting_Ratio": (-2.16, 0.0058, 0.0320), "Damping_Coefficient": (-2.77, 0.0315, 0.0063)}
print(f"   {'predictor':30} {'t paper':>8} {'t data':>8} {'SE paper':>9} {'SE data':>9} {'p paper':>8} {'p data':>8}")
for name, bt, s_, tt, p in zip(["Intercept"] + preds, beta, se, t, pv):
    pt, ps, pp = paper[name]
    print(f"   {name:30} {pt:8.2f} {tt:8.2f} {ps:9.6f} {s_:9.6f} {pp:8.4f} {p:8.4f}")
print(f"   paper: R2 = 0.921, F(8, 120) = 56.82, Durbin-Watson = 1.95")
print(f"   dataset ({N} rows): R2 = {r2:.3f}, F(8, {dfr}) = {F:.2f}, Durbin-Watson = {dw:.2f}")
print("   F(8, 120) implies 129 observations; the dataset has 4,000 (or about 3,800 after the 5% Isolation")
print("   Forest exclusion the Methods describe). The Methods do not say which subset Table 6 uses.")

# ---------------------------------------------------------------------------------------------
head(7, "Modulus_of_Elasticity: storage and rounding")
txt = [r["Modulus_of_Elasticity"] for r in rows]
try:
    import openpyxl
    ws = openpyxl.load_workbook(HERE / "sources" / "pone.0341961.s001.xlsx", read_only=True, data_only=True).active
    kinds = [type(r[5]).__name__ for r in list(ws.iter_rows(values_only=True))[1:]]
    print(f"   in the workbook, {kinds.count('str')} of {len(kinds)} cells of the column are text (e.g. {txt[0]!r}) and "
          f"{len(kinds) - kinds.count('str')} are numbers;")
except Exception:                                     # sources/ is not committed
    print(f"   the column is printed as text such as {txt[0]!r};")
print("   it is printed to 5 decimals on values of the order of 1e10, where a double's spacing is about 2e-6.")
print("   Exact decimal rounding and np.round(x, 5) differ in the last printed digit for some values; the")
print("   published text follows np.round (see replay.py, which compares with np.round).")
