"""The detector window and the quadrant cut against the same steps written out by hand."""

import numpy as np
import pytest
import qoraphasecu as qpc

BACKENDS = ["cpu", *(["cuda"] if qpc.cuda_available() else [])]


@pytest.fixture(params=[(32, 32), (15, 16, 17)], ids=["2D", "3D"])
def case(request):
    shape = request.param
    rng = np.random.default_rng(0)
    start = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    support = np.zeros(shape, bool)
    support[tuple(slice(n // 4, 3 * n // 4) for n in shape)] = True
    return rng.random(shape).astype(np.float32) * 100, support, start.astype(np.complex64)


def run(case, *stages, **changed):
    intensity, support, init = case
    given = {"intensity": intensity, "support": support, "init": init, **changed}
    return qpc.reconstruct(given.pop("intensity"), recipe=qpc.Recipe(*stages), **given)


def gaussian(shape, width):
    axes = np.meshgrid(*[(np.arange(n) - n // 2) / (n * width) for n in shape], indexing="ij")
    return np.exp(-0.5 * sum(a**2 for a in axes))


@pytest.mark.parametrize("backend", BACKENDS)
def test_window_is_the_dimmed_measurement(case, backend):
    """ER leaves nothing outside the support, so runs can be chained through ``init``."""
    er = qpc.ER(4)
    a = run(case, er, backend=backend)
    dimmed = case[0] * gaussian(case[0].shape, 0.7) ** 2
    b = run(case, er, intensity=dimmed, init=a.object, backend=backend)
    c = run(case, er, init=b.object, backend=backend)
    whole = run(case, er, qpc.window(er, width=0.7), er, backend=backend)
    np.testing.assert_allclose(whole.object, c.object, atol=1e-4 * np.abs(c.object).max())
    errors = np.concatenate([a.errors, b.errors, c.errors])
    np.testing.assert_allclose(whole.errors, errors, rtol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_quadrant_cut_is_restored(case, backend):
    n0, n1 = case[0].shape[:2]
    cut = case[1].copy()
    cut[n0 // 2 :] = False
    cut[:, n1 // 2 :] = False
    a = run(case, qpc.ER(2), backend=backend)
    b = run(case, qpc.ER(1), support=cut, init=a.object, backend=backend)
    # ER with the cut support drops what ``init`` had outside it only after the transform,
    # so the comparison starts from an object already inside the cut.
    whole = run(case, qpc.detwin(qpc.ER(1), cut="quadrant"), init=b.object, backend=backend)
    by_hand = run(case, qpc.ER(1), support=cut, init=b.object, backend=backend)
    np.testing.assert_allclose(whole.object, by_hand.object, atol=1e-5)
    np.testing.assert_array_equal(whole.support, case[1])


def test_rejected():
    with pytest.raises(ValueError, match="cut"):
        qpc.detwin(qpc.ER(1), cut="third")
