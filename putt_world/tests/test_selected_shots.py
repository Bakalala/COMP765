import numpy as np
import torch

from evaluate import starts
from golf import COURSES, geodesic_map, simulate
from selected_shots import blocked, bootstrap, matched_control, path_length, search_seed


def test_blocked_start_counts_match_the_benchmark():
    counts = {name: sum(int(blocked(COURSES[name], starts(COURSES[name], seed)).sum()) for seed in (0, 1, 2))
              for name in ("gate", "slalom", "pocket")}
    assert counts == {"gate": 37, "slalom": 45, "pocket": 55}


def test_blocked_rule_on_gate():
    gate = COURSES["gate"]
    assert blocked(gate, np.array([0.15, 0.5]))[0]          # tee: the divider is in the way
    assert not blocked(gate, np.array([0.45, 0.1]))[0]      # the line passes under the divider, through the gap
    assert not blocked(gate, np.array([0.7, 0.5]))[0]       # same side as the cup
    assert not blocked(COURSES["open"], np.array([0.15, 0.5]))[0]


def test_path_length_is_zero_after_a_sink_and_larger_behind_the_wall():
    geodesic = geodesic_map(COURSES["gate"])
    hole = np.array([[0.85, 0.5]])
    assert path_length(geodesic, hole, np.array([True]))[0] == 0.0
    behind, beside = path_length(geodesic, np.array([[0.4, 0.6], [0.6, 0.6]]))
    assert behind > beside + 0.2


def test_search_seed_rule_is_the_pilot_rule():
    assert search_seed(0, 0) == 900_000 and search_seed(2, 19) == 920_019


def test_bootstrap_interval_brackets_the_estimate():
    pairs = [(0, i) for i in range(40)]
    values = {p: float(p[1] < 30) for p in pairs}
    low, high = bootstrap(pairs, lambda picked: np.mean([values[p] for p in picked]), np.random.default_rng(0))
    assert low <= 0.75 <= high and high - low < 0.4


class ExactModel:
    """Latent = position, predictor = the true simulator, probe = identity: every forecast is exact."""

    def __init__(self, course):
        self.course = course

    def encode(self, pos):
        return torch.tensor(np.asarray(pos), dtype=torch.float64)

    def predictor(self, latent, action):
        final, _ = simulate(self.course, latent.numpy(), action.numpy().astype(np.float64))
        return torch.tensor(final)


def test_matched_control_gives_zero_miss_for_an_exact_model():
    course = COURSES["gate"]
    probe = np.vstack([np.eye(2), np.zeros((1, 2))])
    misses = matched_control(ExactModel(course), probe, course, np.array([0.3, 0.5]), np.random.default_rng(0))
    assert misses.shape == (64,)
    assert misses.max() < 1e-6  # float32 actions inside the predictor
