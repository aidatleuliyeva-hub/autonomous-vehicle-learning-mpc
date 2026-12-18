import numpy as np

from src.controllers.state_observer import StateObserver


def test_observer_gain_has_correct_shape() -> None:
    observer = StateObserver()

    assert observer.gain.shape == (4, 2)


def test_observer_error_dynamics_are_stable() -> None:
    observer = StateObserver()

    assert np.all(
        np.abs(observer.error_eigenvalues) < 1.0
    )


def test_observer_estimation_error_converges() -> None:
    observer = StateObserver()

    true_state = np.array(
        [0.3, -0.1, 1.0, np.deg2rad(5.0)]
    )

    initial_error = np.linalg.norm(
        true_state - observer.state
    )

    for _ in range(100):
        measurement = observer.cd @ true_state

        observer.update(
            measurement,
            steering_angle=0.0,
        )

        true_state = observer.ad @ true_state

    final_error = np.linalg.norm(
        true_state - observer.state
    )

    assert final_error < initial_error
    assert final_error < 1e-4


def test_observer_is_unbiased_with_known_curvature() -> None:
    observer = StateObserver()
    x = np.array([0.3, -0.1, 0.4, 0.02])
    # Nonzero, time-varying steering and curvature: the exact error
    # recurrence must also hold away from straight-path equilibrium.
    error_matrix = observer.ad - observer.gain @ observer.cd
    for k in range(100):
        u = 0.02 * np.cos(k / 10)
        curvature = 0.01 + 0.002 * np.sin(k / 5)
        expected = error_matrix @ (x - observer.state)
        y = observer.cd @ x
        observer.update(y, u, curvature=curvature)
        x = (observer.ad @ x + observer.bd.ravel() * u
             + observer.ed.ravel() * curvature)
        np.testing.assert_allclose(x - observer.state, expected, atol=1e-12)
    assert np.linalg.norm(x - observer.state) < 1e-9


def test_observer_without_curvature_has_predicted_bias() -> None:
    observer = StateObserver()
    x = np.zeros(4)
    curvature = 0.01
    for _ in range(100):
        y = observer.cd @ x
        observer.update(y, steering_angle=0.0)
        x = observer.ad @ x + observer.ed.ravel() * curvature
    predicted = np.linalg.solve(
        np.eye(4) - observer.ad + observer.gain @ observer.cd,
        observer.ed.ravel() * curvature,
    )
    np.testing.assert_allclose(x - observer.state, predicted, atol=1e-9)
    assert np.isclose(predicted[2], -0.0125, atol=6e-5)
