"""Where each column sits in the seed-42 stream of NumPy's legacy generator (32-bit words).

Re-runs the recipe of replay.py column by column and, after each call, finds how many 32-bit
Mersenne Twister words the call consumed (by advancing a second, fresh generator one word at a
time until its state equals the first one's). A uniform double takes 2 words; randint and choice
use masked rejection sampling and take a variable number.

Run:  python stream_map.py      (numpy only; takes a few seconds)
"""

import numpy as np

N = 4000
rs = np.random.RandomState(42)
probe = np.random.RandomState(42)
consumed = 0                       # words the probe has advanced


def same(a, b):
    sa, sb = a.get_state(), b.get_state()
    return sa[2] == sb[2] and (sa[1] == sb[1]).all()


def step(name, call):
    global consumed
    start = consumed
    call()
    while not same(rs, probe):
        probe.randint(0, 2**32, size=1, dtype=np.uint32)     # one raw 32-bit word
        consumed += 1
        assert consumed - start < 40000
    n_words = consumed - start
    first_double = start / 2
    print(f"{name:30s} words {start:6d}-{consumed - 1:6d}  ({n_words:6d} words"
          + (f", doubles {start // 2}-{consumed // 2 - 1}" if start % 2 == 0 and n_words % 2 == 0 else "") + ")")


step("Building_Height", lambda: rs.uniform(10, 80, N))
step("Number_of_Storeys", lambda: rs.randint(2, 20, N))
for name, lo, hi in [("Story_Height", 2.5, 4), ("Wall_Thickness", .1, .6), ("Material_Density", 400, 800),
                     ("Modulus_of_Elasticity", 8e9, 16e9), ("Damping_Coefficient", .01, .08),
                     ("Damping_Ratio_per_Storey", .01, .05), ("Floor_Mass", 15000, 80000),
                     ("Natural_Frequency", 1, 8), ("Peak_Ground_Acceleration", .05, .6),
                     ("Spectral_Acceleration", .5, 4), ("Lateral_Load_Resisting_Ratio", .2, .9)]:
    step(name, lambda lo=lo, hi=hi: rs.uniform(lo, hi, N))
step("Connection_Type", lambda: rs.choice(["a", "b", "c"], N))
step("Foundation_Type", lambda: rs.choice(["a", "b", "c"], N))
step("Roof_Type", lambda: rs.choice(["a", "b", "c", "d"], N))
step("Structural_System_Type", lambda: rs.choice(["a", "b", "c"], N))
step("Wall_Layout", lambda: rs.choice(["a", "b", "c"], N))
step("noise for Inter_Storey_Drift", lambda: rs.uniform(0, 0.0039, N))
step("noise for Roof_Displacement", lambda: rs.uniform(0.9, 1.3, N))
print(f"\ntotal: {consumed} words")
