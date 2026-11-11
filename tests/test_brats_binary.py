import numpy as np

from brain_tumor.brats_binary import (
    GAP_SLICES,
    MIN_TUMOR_AREA,
    crop_to_brain,
    candidate_slices,
    match_levels,
    split_patients,
)


def test_patient_split_is_deterministic_and_disjoint():
    keys = [f"p{i:03d}" for i in range(100)]
    first, second = split_patients(keys), split_patients(list(reversed(keys)))
    assert first == second
    counts = {
        name: sum(v == name for v in first.values()) for name in ("train", "validation", "test")
    }
    assert counts == {"train": 60, "validation": 20, "test": 20}


def test_candidates_respect_gap_level_and_class_rules():
    brain = np.full(100, 10_000)
    brain[:10] = 100  # tiny brain area at the extremes: wrong anatomical level
    tumor = np.zeros(100, dtype=int)
    tumor[50:60] = MIN_TUMOR_AREA + 1
    negatives, positives, level = candidate_slices(tumor, brain)
    assert set(positives) == set(range(50, 60))
    assert all(tumor[z] == 0 and z >= 10 for z in negatives)
    assert all(np.min(np.abs(np.arange(50, 60) - z)) >= GAP_SLICES for z in negatives)
    assert level[0] == 0 and level[-1] == 1


def test_no_candidates_without_tumor():
    negatives, positives, _ = candidate_slices(np.zeros(50, dtype=int), np.full(50, 1000))
    assert not len(negatives) and not len(positives)


def test_level_matching_balances_every_band():
    rng = np.random.default_rng(0)
    candidates = [
        (f"p{i}", z, label, rng.uniform(0.3, 0.9) if label else rng.uniform(0.6, 1.0))
        for i in range(40)
        for z, label in ((1, 0), (2, 0), (3, 1), (4, 1))
    ]
    chosen = match_levels(candidates, bins=10, cap=5)
    lookup = {(k, z): lv for k, z, _, lv in candidates}
    for band in range(10):
        labels = [lab for k, z, lab in chosen if min(int(lookup[(k, z)] * 10), 9) == band]
        assert labels.count(0) == labels.count(1)
    assert chosen and all(lookup[(k, z)] >= 0.6 for k, z, _ in chosen)


def test_crop_is_square_and_resized():
    image = np.zeros((240, 240), dtype=np.float32)
    brain = np.zeros_like(image, dtype=bool)
    brain[50:150, 80:120] = True
    image[brain] = 0.5
    out, side = crop_to_brain(image, brain, size=224)
    assert out.size == (224, 224) and side == 100
