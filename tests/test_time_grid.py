import numpy as np
import pytest

from physverify import check_time_grid


def test_step_grid_reaches_target():
    assert check_time_grid(np.linspace(0, 1, 11), 0, 1).ok
    assert check_time_grid([0.5, 1], 0, 1).ok


@pytest.mark.parametrize("end", [np.nextafter(1.0, 0), np.nextafter(1.0, 2)])
def test_roundoff_at_endpoint(end):
    assert check_time_grid([0, end], 0, 1).ok
    assert check_time_grid([0, end], 0, 1, rtol=0).failed


@pytest.mark.parametrize(
    ("times", "reason"),
    [
        (np.arange(0, 1, 0.25), "short of t_end by 0.25"),
        ([0, 1.5], "overshoots t_end by 0.5"),
        ([-0.5, 1], "precedes t0 by 0.5"),
        ([0, 0.5, 0.5, 1], "step 0"),
        ([0.75, 0.5, 1], "step -0.25"),
        ([0, np.nan, 1], "not finite"),
        ([], "nonempty"),
        ([[0, 1]], "one-dimensional"),
    ],
)
def test_invalid_time_grid(times, reason):
    result = check_time_grid(times, 0, 1)
    assert result.status == "FAIL"
    assert reason in result.message


def test_shifted_grid_and_invalid_parameters():
    assert check_time_grid([-1, -1e-15], -1, 0).ok
    with pytest.raises(ValueError, match="rtol"):
        check_time_grid([0, 1], 0, 1, rtol=-1)
    with pytest.raises(ValueError, match="endpoints"):
        check_time_grid([0, 1], 1, 0)


def test_accumulated_roundoff_allows_long_runs_but_not_missing_steps():
    times = [0.0]
    for _ in range(100_000):
        times.append(times[-1] + 1e-5)

    result = check_time_grid(times, 0, 1)
    assert result.ok
    assert f"{4 * len(times) * np.finfo(float).eps:.6g}" in result.message
    assert check_time_grid(times, 0, 1, rtol=1e-12).failed
    assert check_time_grid(times[:-1], 0, 1).failed
