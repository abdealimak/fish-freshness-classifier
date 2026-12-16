"""Generate the synthetic fish-freshness dataset (500 samples, fixed seed)."""
import numpy as np, pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)
N = 500

z = rng.uniform(0, 1, N)                      # hidden "true freshness" (1 = just caught)

def sensory(noise):                           # 5-point score, 5 = best (before raw coding)
    return np.clip(np.rint(1 + 4 * z + rng.normal(0, noise, N)), 1, 5).astype(int)

gill, eye, odour = sensory(0.45), sensory(0.45), sensory(0.55)
days = np.clip(np.rint((1 - z) * 9 + rng.normal(0, 1.2, N)), 0, 12).astype(int)
temp = np.round(np.clip(0.5 + (1 - z) * 5 + rng.normal(0, 1.0, N), -2, 12), 1)

order = np.array(["Spoiled", "Acceptable", "Fresh"])
idx = np.where(z > 0.62, 2, np.where(z > 0.30, 1, 0))
flip = rng.random(N) < 0.04                   # 4% inspector disagreement (label noise)
idx = np.clip(idx + flip * rng.choice([-1, 1], N), 0, 2)

df = pd.DataFrame({
    # RAW inspector scale: 1 = Excellent ... 5 = Very poor (recoded in the notebook)
    "gill_score_raw": 6 - gill,
    "eye_score_raw": 6 - eye,
    "odour_score_raw": 6 - odour,
    "days_since_catch": days,
    "ice_temp_c": temp,
    "freshness_grade": order[idx],
})
df.loc[rng.choice(N, 25, replace=False), "ice_temp_c"] = np.nan   # missing readings
df.to_csv("fish_freshness.csv", index=False)
print(df.shape, df.freshness_grade.value_counts().to_dict(), "missing temp:", df.ice_temp_c.isna().sum())
