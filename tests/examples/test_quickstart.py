"""The quickstart finds the scatterer it simulates."""

import numpy as np
import pytest


@pytest.mark.cuda_extension
def test_quickstart_locates_the_point():
    from examples import quickstart

    found = quickstart.main()
    np.testing.assert_allclose(found, quickstart.POINT, atol=0.1e-3)
