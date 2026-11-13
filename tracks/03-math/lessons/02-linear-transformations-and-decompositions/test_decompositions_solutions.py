import numpy as np
import pytest

from decompositions_solutions import (components_for_variance, compression_ratio, effective_rank,
                                      lora_parameters)


def test_components_for_variance():
    rng = np.random.default_rng(0)
    # Three independent directions with variances 100, 9 and 1 (total 110).
    x = rng.normal(size=(20_000, 3)) * [10.0, 3.0, 1.0]
    assert components_for_variance(x, 0.90) == 1      # 100 / 110 = 0.909
    assert components_for_variance(x, 0.95) == 2      # 109 / 110 = 0.991
    assert components_for_variance(x, 1.0) == 3


def test_lora_parameters():
    full, lora, fraction = lora_parameters(4096, 4096, rank=8)
    assert full == 16_777_216 and lora == 65_536
    assert fraction == pytest.approx(0.0039, abs=1e-4)


def test_compression_ratio():
    assert compression_ratio((1000, 1000), 10) == pytest.approx(0.02001)
    assert compression_ratio((100, 100), 100) > 1     # keeping everything costs more than the original


def test_effective_rank():
    rng = np.random.default_rng(1)
    low_rank = rng.normal(size=(50, 3)) @ rng.normal(size=(3, 40))
    noisy = low_rank + 1e-6 * rng.normal(size=(50, 40))
    assert np.linalg.matrix_rank(noisy) == 40     # strictly, noise makes it full rank
    assert effective_rank(noisy) == 3             # but only three directions matter
