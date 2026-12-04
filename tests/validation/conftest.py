"""A tiny spinning-ball recording shared by the spinning-ball tests."""

import numpy as np
import pytest

from validation.spinning_ball import analysis, field_ii


@pytest.fixture
def make_recording():
    """Build a random recording of 16 samples, 4 channels, 2 angles and 3 frames, with static tissue if asked."""

    def make(tissue=False):
        rng = np.random.default_rng(0)
        ball, sequence = field_ii.Ball(scatterers=10), field_ii.Sequence(angles_deg=(0.0, 4.0), frames=3)
        rc, cr = (rng.normal(size=(16, 4, 2, 3)).astype(np.float32) for _ in range(2))
        extras = (
            field_ii.Tissue(density_per_mm3=1.0),
            10 * rng.normal(size=(16, 4, 2)).astype(np.float32),
            rng.normal(size=(16, 4, 2)).astype(np.float32),
        )
        return analysis.Recording(ball, sequence, rc, cr, 8e-6, *(extras if tissue else ()))

    return make
