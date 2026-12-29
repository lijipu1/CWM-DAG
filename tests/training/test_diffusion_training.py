from __future__ import annotations

import numpy as np

from src.training.diffusion_training import (
    _evaluate_groups,
    _sample_stratified_indices,
    _training_or_validation_groups,
)


class _RecordingTrainer:
    def __init__(self) -> None:
        self.seeds: list[int] = []

    def evaluate(self, _batch, *, seed: int):
        self.seeds.append(seed)
        return {
            "noise_prediction_loss": float(seed),
            "finite": True,
        }


class _Dataset:
    sample_origin = None
    counterfactual_group_id = None

    def batch(self, indices):
        return tuple(indices)


def test_diffusion_validation_noise_is_deterministic_per_fixed_group() -> None:
    trainer = _RecordingTrainer()
    groups = (np.asarray([1, 2]), np.asarray([3, 4]))

    first = _evaluate_groups(trainer, _Dataset(), groups, seed=1007)
    second = _evaluate_groups(trainer, _Dataset(), groups, seed=1007)

    assert trainer.seeds == [1007, 1008, 1007, 1008]
    assert first == second


def test_counterfactual_stratified_batch_has_exact_requested_mix() -> None:
    origin = np.asarray([0] * 20 + [1] * 4, np.uint8)
    selected = _sample_stratified_indices(
        indices=np.arange(len(origin)),
        sample_origin=origin,
        batch_size=10,
        rng=np.random.default_rng(7),
        counterfactual_fraction=0.4,
    )

    assert len(selected) == 10
    assert int(origin[selected].sum()) == 4


def test_counterfactual_validation_groups_are_fixed_and_stratified() -> None:
    dataset = _Dataset()
    dataset.sample_origin = np.asarray([0] * 20 + [1] * 4, np.uint8)
    kwargs = {
        "dataset": dataset,
        "indices": np.arange(24),
        "batch_size": 8,
        "maximum_batches": 3,
        "seed": 49,
        "counterfactual_fraction": 0.5,
    }

    first = _training_or_validation_groups(**kwargs)
    second = _training_or_validation_groups(**kwargs)

    assert all(np.array_equal(left, right) for left, right in zip(first, second))
    assert all(int(dataset.sample_origin[group].sum()) == 4 for group in first)


def test_paired_counterfactual_batch_keeps_two_rows_per_group() -> None:
    origin = np.asarray([0] * 20 + [1] * 8, np.uint8)
    groups = np.asarray(
        [""] * 20 + ["a", "a", "b", "b", "c", "c", "d", "d"]
    )
    selected = _sample_stratified_indices(
        indices=np.arange(len(origin)),
        sample_origin=origin,
        batch_size=8,
        rng=np.random.default_rng(8),
        counterfactual_fraction=0.5,
        counterfactual_group_id=groups,
        require_pairs=True,
    )

    chosen = groups[selected[origin[selected] == 1]]
    unique, counts = np.unique(chosen, return_counts=True)
    assert len(unique) == 2
    assert counts.tolist() == [2, 2]
