"""The per-class floor of the pool cut."""

import numpy as np
import pandas as pd

from tabgym.data.beyondarena_corpus import stratified_positions


def _frame(n_a: int, n_b: int) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.DataFrame({"target": ["A"] * n_a + ["B"] * n_b})
    return frame, np.arange(n_a + n_b)


def test_floor_keeps_the_rare_class():
    frame, positions = _frame(50_000, 870)
    kept = stratified_positions(frame, positions, "target", "classification", 1024, 7, class_floor=128)
    labels = frame["target"].iloc[kept]
    assert len(kept) == 1024
    # 128 from the floor, then a share of the 768 spare slots in proportion
    # to the rows beyond the floor: 742 of 50,742 is 11 more.
    assert (labels == "B").sum() == 139
    assert (labels == "A").sum() == 885
    assert list(kept) == sorted(kept)


def test_floor_keeps_all_rows_of_a_class_below_it():
    frame, positions = _frame(50_000, 9)
    kept = stratified_positions(frame, positions, "target", "classification", 512, 7, class_floor=32)
    labels = frame["target"].iloc[kept]
    assert len(kept) == 512
    assert (labels == "B").sum() == 9


def test_floor_fills_the_rest_in_proportion():
    frame = pd.DataFrame({"target": ["A"] * 6000 + ["B"] * 3000 + ["C"] * 100})
    positions = np.arange(len(frame))
    kept = stratified_positions(frame, positions, "target", "classification", 1024, 3, class_floor=128)
    counts = frame["target"].iloc[kept].value_counts()
    assert counts["C"] == 100
    assert counts["A"] + counts["B"] == 924
    # The 668 slots beyond the two floors split in proportion to the rows
    # beyond each floor, 5,872 to 2,872.
    extra_a, extra_b = counts["A"] - 128, counts["B"] - 128
    assert extra_a + extra_b == 668
    assert abs(extra_a / extra_b - 5872 / 2872) < 0.02


def test_zero_floor_is_the_proportional_cut():
    frame, positions = _frame(50_000, 870)
    plain = stratified_positions(frame, positions, "target", "classification", 1024, 7)
    explicit = stratified_positions(frame, positions, "target", "classification", 1024, 7, class_floor=0)
    assert list(plain) == list(explicit)
    assert (frame["target"].iloc[plain] == "B").sum() == 18


def test_floor_leaves_a_short_split_alone():
    frame, positions = _frame(500, 20)
    kept = stratified_positions(frame, positions, "target", "classification", 1024, 7, class_floor=128)
    assert list(kept) == list(positions)


def test_floor_shrinks_to_an_equal_share_when_the_classes_do_not_fit():
    frame = pd.DataFrame({"target": [str(c) for c in range(9) for _ in range(2000)]})
    positions = np.arange(len(frame))
    kept = stratified_positions(frame, positions, "target", "classification", 1024, 5, class_floor=128)
    counts = frame["target"].iloc[kept].value_counts()
    assert len(kept) == 1024
    assert len(counts) == 9
    assert counts.min() >= 1024 // 9
