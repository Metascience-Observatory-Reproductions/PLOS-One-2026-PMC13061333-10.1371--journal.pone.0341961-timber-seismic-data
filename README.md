# Reproducing data in "AI-assisted optimization design of seismic performance parameters for timber structures" with a random number generator

**Summary**
- All **80,000 cells** of the paper's S1 File (4,000 rows x 20 columns of a "Timber Seismic Performance Dataset") are reproduced exactly by one NumPy program: `np.random.seed(42)`, then uniform, integer and categorical draws in sheet order.
- The two outcome columns, Inter_Storey_Drift and Roof_Displacement, are reproduced as simple functions of the inputs plus further uniform draws. The first four rows are also printed in the paper's Table 3.
- The paper calls the data "a secondary dataset publicly available through the Kaggle repository", "recorded and simulation-based" (Limitations) and, in Table 2, "real-world data". It does not say the values were drawn from a random number generator.
- The paper's Table 3 prints seven rows under the labels of other rows, and Table 6 (regression) does not match a regression on the dataset (R² 0.921 reported, 0.714 computed).

## Paper

Wei D., Ding Y., Zhou F., Zhang X. "AI-assisted optimization design of seismic performance parameters for timber structures." *PLOS One* 2026; 21(4): e0341961, published 8 April 2026.
[doi:10.1371/journal.pone.0341961](https://doi.org/10.1371/journal.pone.0341961) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC13061333).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The paper proposes a gradient-boosted random-forest model tuned by a "Scalable Cheetah Optimizer" to predict "inter-story drift and roof displacement" of timber buildings. Its data are the S1 File, `pone.0341961.s001.xlsx`, one sheet (`Timber_Seismic_Performance_Data`) of 4,000 rows. `timber_seismic_performance_data.csv` is that sheet transcribed, with a `Sheet_Row` column added; `table3.csv` is the paper's Table 3.

What the paper says about the data:
- Abstract: "The dataset consists of 4,000 timber building samples obtained from a publicly available Kaggle repository (Timber Seismic Performance Dataset)."
- Section 3.1 (Data acquisition): "The Timber Seismic Performance Dataset referenced in this work is a secondary dataset publicly available through the Kaggle repository", and it "contains detailed information on the structural and seismic characteristics of timber buildings".
- Section 2.4 (Knowledge gap), Table 2: "Large, diverse dataset enables robust, generalizable seismic prediction"; "AI-optimized framework validated with real-world data for accurate 3D seismic prediction"; "Real seismic data validation ensures practical, reliable design".
- Section 5.1 (Limitations and future work): "the dataset predominantly depends on recorded and simulation-based data rather than comprehensive real-world experimental observations".
- Data Availability: "All relevant data are within the manuscript." S1 File: "We have uploaded the minimal dataset underlying the findings of this study as Supporting Information".
- In the peer-review history that Europe PMC prints with the article, the authors answer a reviewer that the dataset covers "seismic intensity scenarios generated through simulation-based analysis". That sentence is in the author response, not in the article.

## Finding

One program regenerates every cell:

```python
import numpy as np

np.random.seed(42)
N = 4000
BH   = np.random.uniform(10, 80, N)             # Building_Height
NS   = np.random.randint(2, 20, N)              # Number_of_Storeys (2..19)
SH   = np.random.uniform(2.5, 4.0, N)           # Story_Height
WT   = np.random.uniform(0.1, 0.6, N)           # Wall_Thickness
MD   = np.random.uniform(400, 800, N)           # Material_Density
E    = np.random.uniform(8e9, 16e9, N)          # Modulus_of_Elasticity
DC   = np.random.uniform(0.01, 0.08, N)         # Damping_Coefficient
DR   = np.random.uniform(0.01, 0.05, N)         # Damping_Ratio_per_Storey
FM   = np.random.uniform(15000, 80000, N)       # Floor_Mass
NF   = np.random.uniform(1, 8, N)               # Natural_Frequency
PGA  = np.random.uniform(0.05, 0.6, N)          # Peak_Ground_Acceleration
SA   = np.random.uniform(0.5, 4.0, N)           # Spectral_Acceleration
LLR  = np.random.uniform(0.2, 0.9, N)           # Lateral_Load_Resisting_Ratio
conn = np.random.choice(["Steel Joints", "Timber Pegs", "Hybrid Connectors"], N)
fnd  = np.random.choice(["Shallow", "Deep", "Pile"], N)
roof = np.random.choice(["Flat", "Gable", "Hip", "Sawtooth"], N)
sys_ = np.random.choice(["Moment Frame", "Shear Wall", "Hybrid System"], N)
lay  = np.random.choice(["Symmetric", "Asymmetric", "Cross-Braced"], N)
drift = 0.0001 + 0.00023 * BH * PGA / (E / 1e10) + np.random.uniform(0, 0.0039, N)
disp  = drift * NS * np.random.uniform(0.9, 1.3, N)       # unrounded drift
# every numeric column is published as np.round(x, 5)
```

- **Inputs.** The 13 numeric inputs are independent uniform draws on round ranges (for example Building_Height 10-80 m, Material_Density 400-800 kg/m³), and Number_of_Storeys is an integer draw from 2 to 19. The five categorical columns are equal-probability draws from 3 or 4 labels.
- **Outcomes.** Inter_Storey_Drift is a formula of Building_Height, Peak_Ground_Acceleration and Modulus_of_Elasticity plus a uniform 0 to 0.0039 term. Roof_Displacement is the **unrounded** drift times Number_of_Storeys times a uniform 0.9 to 1.3 factor. Using the rounded drift does not reproduce the last digits.
- **One stream.** The columns are consecutive in the stream in sheet order (Technical notes). The paper does not say that any value was simulated or drawn from a generator.
- **Screen vs this repo.** The screen matched 12,453 cells (Building_Height, Story_Height, Wall_Thickness and the first 453 Material_Density cells), because it examines only the first 16,000 draws. The same program reproduces everything else.

Run `python replay.py` (NumPy only). It regenerates all cells, writes `compare.csv` and exits non-zero on any mismatch:

    numeric: 56000 of 56000 cells reproduced
    integer: 4000 of 4000 cells reproduced
    categorical: 20000 of 20000 cells reproduced

    80000 of 80000 published cells reproduced exactly (20 columns x 4000 rows, numeric cells at 5 decimals).

## Published vs generated values

First two and last rows of the sheet, generated values rounded as printed; `compare.csv` has all 80,000 pairs with exact generator output and differences.

<table>
<tr><th>Sheet row</th><th></th><th>Building Height</th><th>Storeys</th><th>Story Height</th><th>Wall Thickness</th><th>Material Density</th><th>Modulus of Elasticity</th><th>Floor Mass</th><th>Inter Storey Drift</th><th>Roof Displacement</th><th>Connection Type</th></tr>
<tr><td rowspan="2">2</td><td>published</td><td>36.21781</td><td>11</td><td>3.91272</td><td>0.16088</td><td>701.68044</td><td>9854371123.64764</td><td>74798.29487</td><td>0.00246</td><td>0.02655</td><td>Timber Pegs</td></tr>
<tr><td>generated</td><td>36.21781</td><td>11</td><td>3.91272</td><td>0.16088</td><td>701.68044</td><td>9854371123.64764</td><td>74798.29487</td><td>0.00246</td><td>0.02655</td><td>Timber Pegs</td></tr>
<tr><td rowspan="2">3</td><td>published</td><td>76.55</td><td>6</td><td>3.40562</td><td>0.5326</td><td>496.96884</td><td>11436811313.34118</td><td>19779.62756</td><td>0.00602</td><td>0.03641</td><td>Hybrid Connectors</td></tr>
<tr><td>generated</td><td>76.55</td><td>6</td><td>3.40562</td><td>0.5326</td><td>496.96884</td><td>11436811313.34118</td><td>19779.62756</td><td>0.00602</td><td>0.03641</td><td>Hybrid Connectors</td></tr>
<tr><td rowspan="2">4001</td><td>published</td><td>21.29572</td><td>7</td><td>2.5645</td><td>0.45272</td><td>453.41159</td><td>13407481310.81576</td><td>39494.55778</td><td>0.00351</td><td>0.02726</td><td>Timber Pegs</td></tr>
<tr><td>generated</td><td>21.29572</td><td>7</td><td>2.5645</td><td>0.45272</td><td>453.41159</td><td>13407481310.81576</td><td>39494.55778</td><td>0.00351</td><td>0.02726</td><td>Timber Pegs</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **The input columns behave like independent uniform draws.**
   - Each of the 12 continuous inputs lies inside its range and passes a Kolmogorov-Smirnov test against a uniform distribution (p = 0.14 to 0.93).
   - The 78 pairs of numeric inputs have a mean |r| of 0.012 (largest 0.069), which is what independent draws give.
2. **Building_Height is unrelated to Number_of_Storeys x Story_Height.** Their correlation is 0.008, and Building_Height / (Number_of_Storeys x Story_Height) ranges from 0.15 to 15.25; 43.5% of buildings are more than 1.5 times their storeys' summed height.
3. **The outcomes are bounded functions of a few inputs.** After removing the formula, the drift remainder fills 0 to 0.0039 evenly (all 4,000 inside the bounds), and Roof_Displacement / (drift x storeys) fills 0.9 to 1.3 evenly. Eight inputs (wall thickness, density, floor mass, frequency, spectral acceleration, both damping columns, load-resisting ratio) have no relation with either (|r| at most 0.041).
4. **Section 4.6's correlations match the 4,000-row dataset**: Building_Height with Roof_Displacement 0.354 and with Inter_Storey_Drift 0.545, Number_of_Storeys with Roof_Displacement 0.660, drift with displacement 0.670. The paper quotes "0.35-0.54", "0.66" and "0.67".
5. **Table 3 labels are shifted.** All 80 printed cells equal rows 1-4 of the dataset, but the last seven rows carry the labels of the first seven. For example "Inter-Story Drift (m)" holds Connection_Type values and "Wall Thickness (m)" holds the drift values.
6. **Table 6 does not match a regression on the dataset.** Regressing Roof_Displacement on the eight listed predictors gives R² = 0.714, F(8, 3991) = 1,244 and Durbin-Watson 2.01. The paper reports R² = 0.921, F(8, 120) = 56.82 and Durbin-Watson 1.95; its F degrees of freedom imply 129 observations. Four predictors that Table 6 marks significant (Wall_Thickness, Material_Density, Lateral_Load_Resisting_Ratio, Damping_Coefficient) have p = 0.27, 0.73, 0.23 and 0.90 in the dataset.
7. **Modulus_of_Elasticity is stored as text** in 3,983 of 4,000 workbook cells, at 5 decimals on values near 1e10. Exact decimal rounding of the generated values would differ from the published text in 413 cells; `np.round(x, 5)` matches all 4,000, so the cells follow NumPy's rounding.

## Not explained

- **Origin of the dataset.** The paper cites a Kaggle page for the data. I did not retrieve that page or its dataset, so whether the file was identical there, who generated it, and how its values were produced are unknown. The repository does not show the authors generated the values.
- **Table 6 and the models.** Table 6 and the results in Tables 7-9 were not reproduced; the paper gives no code or train/test split, and the subset kept by the Isolation Forest step is not specified. The seven shifted Table 3 labels may be a formatting error.
- **The formula's exact form.** The constants reproduce every drift value; algebraically equal forms exist.

## Open checks

- Compare the Kaggle file with S1 (not downloaded here: the rules for this reproduction allow only the paper's own open-access files).
- Ask what Table 6's 129 observations are.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-11).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Technical notes

- The generator is NumPy's legacy `RandomState` (Mersenne Twister, seed 42). It is the Python `np.random.*` global interface, consistent with the paper's "Python 3.10" (Table 5).
- A uniform column takes 4,000 doubles, 2 x 32-bit words each, so 8,000 words. `np.random.randint(2, 20, 4000)` uses masked rejection sampling and consumes 7,095 words, an odd count that shifts every later double by one word. The screen therefore reports the later columns as `numpy_legacy:uniform:w1`, starting at doubles 7547, 11547 and 15547.
- Each `np.random.choice(list, 4000)` also consumes a variable number of words (4,000 to 5,398). The two noise draws for drift and displacement come last. `python stream_map.py` prints the word range of every column; the whole table uses 144,550 words.
- Structural_System_Type's label order is Moment Frame, Shear Wall, Hybrid System. Other orders reproduce about a third of the cells or none.
- The stream is NumPy's legacy `RandomState(42)`, not MATLAB's default stream (seed 5489). `rngdetect_replay_kit/` also carries a MATLAB/Octave replay of the Building_Height block (4,000 of 4,000 cells in Octave); there is no R replay.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper
presents as data or results exactly from a standard random-number generator with a
well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
authors probably used that language), so you do not need to trust any detection tool: run
them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and
this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
cell it reports as reproduced equals the published value, and any published cell that does
not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's
output. It does not show how they got there. There can be innocent explanations, such as a
placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
anonymisation. The sections above state what the paper says about the values and what is
still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | pone.0341961.s001.xlsx [Timber_Seismic_Performance_Data], column 'Building_Height' | `np.random.seed(42)`, then `10 + 70 * np.random.random_sample(4000)` | `rng(42)`, then `10 + 70 * rand(4000, 1)` | 0–3999 | 4000 of 4000 |
| F1B2 | pone.0341961.s001.xlsx [Timber_Seismic_Performance_Data], column 'Story_Height' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `2.5 + 1.5 * np.random.random_sample(11547)` | — | 7547–11546 | 4000 of 4000 |
| F1B3 | pone.0341961.s001.xlsx [Timber_Seismic_Performance_Data], column 'Wall_Thickness' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `0.1 + 0.5 * np.random.random_sample(15547)` | — | 11547–15546 | 4000 of 4000 |
| F1B4 | pone.0341961.s001.xlsx [Timber_Seismic_Performance_Data], column 'Material_Density' | `np.random.seed(42)`, then `np.random.randint(0, 2**16)`, then `400 + 400 * np.random.random_sample(16000)` | — | 15547–15999 | 453 of 453 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | the paper, the values, the generating recipe, checks, what is not explained, status |
| `timber_seismic_performance_data.csv` | the S1 File sheet, transcribed (text as stored in the workbook) |
| `table3.csv` | the paper's Table 3, as printed |
| `replay.py` | regenerates the 80,000 cells with NumPy and compares each; exits non-zero on any mismatch |
| `checks.py` | consistency checks that need no generator (needs `scipy`) |
| `stream_map.py` | the position of every column in the seed-42 stream |
| `compare.csv` | published, generated (the generator's exact output) and diff (published - generated), per column; written by `replay.py` |
| `sources/` | the S1 workbook and the article XML for local reference; not committed (see `.gitignore`) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python stream_map.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding statement). "The author(s) received no specific funding for this work."
