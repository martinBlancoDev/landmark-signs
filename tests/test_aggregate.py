import numpy as np
import pandas as pd
from scipy import stats

from landmark_signs.aggregate import load_results, summarize


def fake_results(path):
    rows = []
    t = 0
    for variant, offset in (("a", 0.0), ("b", 0.1)):
        for f, fold in enumerate(("S01", "S02", "S03")):
            for seed in (0, 1):
                t += 1
                rows.append({"experiment": "e", "variant": variant, "fold": fold, "seed": seed, "condition": "clean",
                             "config_hash": "h1", "status": "ok", "top1": 0.5 + offset + 0.1 * f + 0.02 * seed,
                             "top5": 1.0, "macro_f1": 0.4, "timestamp": f"2026-12-13T10:00:{t:02d}"})
    # a stale config (older hash), a duplicated key (older timestamp first), and a fold without test data
    rows.append({**rows[0], "config_hash": "h0", "top1": 0.0, "timestamp": "2026-12-13T09:00:00"})
    rows.append({**rows[1], "top1": 0.0, "timestamp": "2026-12-13T09:30:00"})
    rows.append({**rows[2], "fold": "S04", "status": "no_test_data", "top1": np.nan, "timestamp": "2026-12-13T11:00:00"})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_filter_dedup_and_statistics(tmp_path):
    f = tmp_path / "e.csv"
    fake_results(f)
    df = load_results(f)
    assert len(df) == 12 and (df["status"] == "ok").all() and set(df["config_hash"]) == {"h1"}
    assert df["top1"].min() >= 0.5  # stale-hash and older duplicate rows are gone
    s = summarize(df).set_index("variant")
    fold_means = np.array([0.51, 0.61, 0.71])  # seeds 0/1 differ by 0.02 -> fold mean = base + 0.01
    assert s.loc["a", "n_folds"] == 3 and s.loc["a", "n_seeds"] == 2 and s.loc["a", "n_rows"] == 6
    assert np.isclose(s.loc["a", "top1_mean"], fold_means.mean())
    assert np.isclose(s.loc["a", "top1_std_folds"], fold_means.std(ddof=1))
    hw = stats.t.ppf(0.975, 2) * fold_means.std(ddof=1) / np.sqrt(3)
    assert np.isclose(s.loc["a", "top1_ci95_hi"] - s.loc["a", "top1_mean"], hw)
    seed_means = np.array([0.6, 0.62])
    assert np.isclose(s.loc["a", "top1_std_seeds"], seed_means.std(ddof=1))
    assert np.isclose(s.loc["b", "top1_mean"], fold_means.mean() + 0.1)
    assert s.loc["a", "top5_std_folds"] == 0
