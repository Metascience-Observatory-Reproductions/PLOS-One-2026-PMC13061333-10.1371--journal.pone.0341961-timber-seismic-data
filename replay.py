"""Regenerate the S1 File dataset of PMC13061333 from np.random.seed(42).

Paper: "AI-assisted optimization design of seismic performance parameters for timber structures",
PLOS One 2026, e0341961. https://doi.org/10.1371/journal.pone.0341961

The supplementary dataset (S1 File, pone.0341961.s001.xlsx, transcribed in
timber_seismic_performance_data.csv) has 4,000 rows and 20 columns. One program that seeds NumPy's
legacy generator once with 42 and draws the columns in sheet order regenerates every cell:

  - 13 input columns: uniform draws (np.random.uniform) and one randint (Number_of_Storeys);
  - 5 categorical columns: np.random.choice over a short list;
  - Inter_Storey_Drift = 0.0001 + 0.00023 * Building_Height * Peak_Ground_Acceleration
                         / (Modulus_of_Elasticity / 1e10) + uniform(0, 0.0039);
  - Roof_Displacement  = Inter_Storey_Drift * Number_of_Storeys * uniform(0.9, 1.3),
    where Inter_Storey_Drift is the unrounded value.

Numeric cells are compared at their printed precision (5 decimals): a cell is reproduced when
np.round(generated, 5) equals the published value exactly. (For Modulus_of_Elasticity, which is of
the order of 1e10, np.round's float scaling differs from exact decimal rounding in the last printed
digit for 413 cells; the published text equals np.round's output in all 4,000. See checks.py.) Categorical cells are compared as text.

Run:  python replay.py      (needs only numpy; exits non-zero if any cell fails to reproduce)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 4000

# --- the generating recipe ---------------------------------------------------------------
np.random.seed(42)
gen = {}
gen["Building_Height"] = np.random.uniform(10, 80, N)
gen["Number_of_Storeys"] = np.random.randint(2, 20, N)            # integers 2..19
gen["Story_Height"] = np.random.uniform(2.5, 4.0, N)
gen["Wall_Thickness"] = np.random.uniform(0.1, 0.6, N)
gen["Material_Density"] = np.random.uniform(400, 800, N)
gen["Modulus_of_Elasticity"] = np.random.uniform(8e9, 16e9, N)
gen["Damping_Coefficient"] = np.random.uniform(0.01, 0.08, N)
gen["Damping_Ratio_per_Storey"] = np.random.uniform(0.01, 0.05, N)
gen["Floor_Mass"] = np.random.uniform(15000, 80000, N)
gen["Natural_Frequency"] = np.random.uniform(1, 8, N)
gen["Peak_Ground_Acceleration"] = np.random.uniform(0.05, 0.6, N)
gen["Spectral_Acceleration"] = np.random.uniform(0.5, 4.0, N)
gen["Lateral_Load_Resisting_Ratio"] = np.random.uniform(0.2, 0.9, N)
gen["Connection_Type"] = np.random.choice(["Steel Joints", "Timber Pegs", "Hybrid Connectors"], N)
gen["Foundation_Type"] = np.random.choice(["Shallow", "Deep", "Pile"], N)
gen["Roof_Type"] = np.random.choice(["Flat", "Gable", "Hip", "Sawtooth"], N)
gen["Structural_System_Type"] = np.random.choice(["Moment Frame", "Shear Wall", "Hybrid System"], N)
gen["Wall_Layout"] = np.random.choice(["Symmetric", "Asymmetric", "Cross-Braced"], N)
drift = (0.0001
         + 0.00023 * gen["Building_Height"] * gen["Peak_Ground_Acceleration"]
         / (gen["Modulus_of_Elasticity"] / 1e10)
         + np.random.uniform(0, 0.0039, N))
gen["Inter_Storey_Drift"] = drift
gen["Roof_Displacement"] = drift * gen["Number_of_Storeys"] * np.random.uniform(0.9, 1.3, N)

CATEGORICAL = {"Connection_Type", "Foundation_Type", "Roof_Type", "Structural_System_Type", "Wall_Layout"}
INTEGER = {"Number_of_Storeys"}
DECIMALS = 5

# --- compare with the published dataset ----------------------------------------------------
rows = list(csv.DictReader(open(HERE / "timber_seismic_performance_data.csv", encoding="utf-8")))
assert len(rows) == N, len(rows)
columns = list(gen)
assert columns == [c for c in rows[0] if c != "Sheet_Row"], "column order differs from the sheet"

out = [{"Sheet_Row": r["Sheet_Row"]} for r in rows]
tally = {}
for col in columns:
    kind = "categorical" if col in CATEGORICAL else "integer" if col in INTEGER else "numeric"
    pub_txt = [r[col] for r in rows]
    if kind == "categorical":
        ok = [str(g) == p for g, p in zip(gen[col], pub_txt)]
    elif kind == "integer":
        ok = [int(g) == int(p) for g, p in zip(gen[col], pub_txt)]
    else:
        ok = [float(np.round(g, DECIMALS)) == float(p) for g, p in zip(gen[col], pub_txt)]
    t = tally.setdefault(kind, [0, 0])
    t[0] += sum(ok)
    t[1] += len(ok)
    for i, (g, p) in enumerate(zip(gen[col], pub_txt)):
        out[i][f"{col}_published"] = p
        if kind == "categorical":
            out[i][f"{col}_generated"] = str(g)
            out[i][f"{col}_diff"] = ""
        elif kind == "integer":
            out[i][f"{col}_generated"] = str(int(g))
            out[i][f"{col}_diff"] = "0" if int(g) == int(p) else str(int(p) - int(g))
        else:
            d = float(p) - float(g)
            out[i][f"{col}_generated"] = repr(float(g))
            out[i][f"{col}_diff"] = "0" if d == 0 else f"{d:.2e}"
    print(f"{col:30s} {sum(ok)}/{len(ok)}")

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

E = "Modulus_of_Elasticity"
exact_dec = sum(round(float(g), DECIMALS) != float(r[E]) for g, r in zip(gen[E], rows))
print(f"\nnote: for {E} (values near 1e10), exact decimal rounding of the generated value would differ "
      f"from the published text in {exact_dec} cells; np.round(x, 5) matches all {N}.")
print()
for kind, (ok, n) in tally.items():
    print(f"{kind}: {ok} of {n} cells reproduced")
ok = sum(v[0] for v in tally.values())
n = sum(v[1] for v in tally.values())
print(f"\n{ok} of {n} published cells reproduced exactly ({len(columns)} columns x {N} rows, "
      f"numeric cells at {DECIMALS} decimals).")
sys.exit(0 if ok == n else 1)
