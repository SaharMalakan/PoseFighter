import numpy as np

from posefighter.core.filters import Ema, OneEuroFilter

FPS = 30.0


def _times(n: int) -> np.ndarray:
    return np.arange(n) / FPS


def test_constant_input_unchanged():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.3)
    out = [f(0.42, t) for t in _times(60)]
    np.testing.assert_allclose(out, 0.42)


def test_constant_array_unchanged():
    f = OneEuroFilter(min_cutoff=1.5, beta=0.05)
    x = np.linspace(0, 1, 66).reshape(33, 2)
    for t in _times(20):
        out = f(x, t)
    np.testing.assert_allclose(out, x)


def test_reduces_noise_variance():
    rng = np.random.default_rng(1)
    x = 0.5 + rng.normal(0, 0.01, 600)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.3)
    out = np.array([f(v, t) for v, t in zip(x, _times(600), strict=True)])
    assert out[30:].var() < 0.3 * x[30:].var()


def test_step_follows_with_bounded_lag_and_beta_speeds_up():
    x = np.r_[np.zeros(30), np.ones(30)]
    t = _times(60)

    def frames_to_90(beta: float) -> int:
        f = OneEuroFilter(min_cutoff=1.0, beta=beta)
        out = np.array([f(v, ti) for v, ti in zip(x, t, strict=True)])
        return int(np.argmax(out[30:] >= 0.9))

    fast, slow = frames_to_90(0.3), frames_to_90(0.0)
    assert fast <= 8  # ≤ ~270 ms bei 30 FPS
    assert fast < slow  # adaptive Grenzfrequenz reagiert schneller als ein fester Tiefpass


def test_nan_passthrough_keeps_state():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    f(1.0, 0.0)
    assert np.isnan(f(np.nan, 1 / FPS))
    out = f(1.0, 2 / FPS)
    assert np.isclose(out, 1.0)


def test_array_with_partial_nan():
    f = OneEuroFilter()
    f(np.array([1.0, 2.0]), 0.0)
    out = f(np.array([np.nan, 2.0]), 1 / FPS)
    assert np.isnan(out[0]) and np.isclose(out[1], 2.0)


def test_same_timestamp_no_update():
    f = OneEuroFilter(min_cutoff=1.0)
    f(0.0, 0.0)
    a = f(1.0, 1 / FPS)
    b = f(5.0, 1 / FPS)  # gleicher Zeitstempel → kein neues Bild
    assert a == b


def test_reinit_after_gap():
    f = OneEuroFilter(min_cutoff=0.1, max_gap_s=0.5)
    f(0.0, 0.0)
    assert f(1.0, 2.0) == 1.0  # nach langer Lücke neu initialisiert statt geglättet


def test_ema_fps_independent():
    a, b = Ema(0.02), Ema(0.02)
    a.reset(0.0, 0.0)
    b.reset(0.0, 0.0)
    for t in np.arange(1, 61) / 30.0:
        a.update(1.0, t)
    for t in np.arange(1, 31) / 15.0:
        b.update(1.0, t)
    assert abs(a.value - b.value) < 1e-9
