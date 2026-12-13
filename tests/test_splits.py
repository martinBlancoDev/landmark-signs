import pandas as pd

from landmark_signs.splits import (
    learning_curve_splits,
    loso_splits,
    pick_test_signers,
    subsample_repetitions,
)

SIGNERS = list(range(1, 11))


def test_loso_folds():
    splits = loso_splits(SIGNERS, seed=0)
    assert [s.test_signer for s in splits] == SIGNERS
    for s in splits:
        assert s.val_signer is not None and s.val_signer != s.test_signer
        assert s.test_signer not in s.train_signers and s.val_signer not in s.train_signers
        assert len(s.train_signers) == 8
        assert set(s.train_signers) | {s.val_signer, s.test_signer} == set(SIGNERS)
    assert loso_splits(SIGNERS, 0) == splits  # deterministic
    vals = {tuple(x.val_signer for x in loso_splits(SIGNERS, seed)) for seed in range(5)}
    assert len(vals) > 1  # the validation signer changes with the seed
    no_val = loso_splits(SIGNERS, 0, with_val=False)
    assert all(s.val_signer is None and len(s.train_signers) == 9 for s in no_val)
    assert [s.fold for s in loso_splits(SIGNERS, 0, test_signers=[3, 7])] == ["S03", "S07"]


def test_learning_curve_splits_nested_and_disjoint():
    tests = pick_test_signers(SIGNERS, 5, seed=0)
    assert len(tests) == 5 and tests == pick_test_signers(SIGNERS, 5, seed=0)
    ks = [1, 2, 3, 5, 7, 9]
    splits = learning_curve_splits(SIGNERS, tests, ks, n_draws=2, seed=0)
    assert len(splits) == 5 * 2 * len(ks)
    by = {}
    for s in splits:
        assert s.test_signer not in s.train_signers and len(s.train_signers) == s.k
        if s.k == 9:
            assert s.val_signer is None
        else:
            assert s.val_signer not in s.train_signers and s.val_signer != s.test_signer
        by.setdefault((s.test_signer, s.draw), []).append(s)
    for group in by.values():
        group.sort(key=lambda s: s.k)
        for a, b in zip(group[:-1], group[1:]):
            assert set(a.train_signers) <= set(b.train_signers)  # nested
        assert len({s.val_signer for s in group if s.val_signer is not None}) == 1
    # the two draws differ
    t = tests[0]
    assert by[(t, 0)][0].train_signers != by[(t, 1)][0].train_signers or \
        by[(t, 0)][2].train_signers != by[(t, 1)][2].train_signers


def test_subsample_repetitions_consistent_across_cameras():
    rows = [{"signer": s, "label_idx": c, "repetition": r, "camera": cam}
            for s in (1, 2) for c in range(3) for r in (1, 2, 3) for cam in (0, 1)]
    df = pd.DataFrame(rows)
    assert subsample_repetitions(df, "all", 0) is df
    one = subsample_repetitions(df, 1, seed=0)
    g = one.groupby(["signer", "label_idx"])
    assert (g["repetition"].nunique() == 1).all() and (g.size() == 2).all()  # same rep on both cameras
    assert subsample_repetitions(df, 1, seed=0).equals(one)
    two = subsample_repetitions(df, 2, seed=1)
    assert (two.groupby(["signer", "label_idx"])["repetition"].nunique() == 2).all()
