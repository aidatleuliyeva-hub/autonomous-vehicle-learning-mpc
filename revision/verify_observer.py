"""Independent ZOH and known-curvature observer check; writes fresh JSON."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from src.models.linear_bicycle import LinearBicycleModel
from src.controllers.state_observer import StateObserver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/revision/observer.json"))
    args = parser.parse_args()
    model, observer = LinearBicycleModel(), StateObserver()
    a, b, c, _ = model.continuous_matrices()
    e = model.curvature_disturbance_matrix()
    augmented = np.zeros((6, 6))
    augmented[:4, :4], augmented[:4, 4:5], augmented[:4, 5:6] = a, b, e
    zoh = expm(augmented * observer.sample_time)
    np.testing.assert_allclose(observer.ad, zoh[:4, :4], atol=1e-12)
    np.testing.assert_allclose(observer.bd, zoh[:4, 4:5], atol=1e-12)
    np.testing.assert_allclose(observer.ed, zoh[:4, 5:6], atol=1e-12)
    f = observer.ad - observer.gain @ c
    rho = float(max(abs(np.linalg.eigvals(f))))
    assert np.isclose(rho, 0.55)
    kappa = 0.01
    bias = np.linalg.solve(np.eye(4) - f, observer.ed.ravel() * kappa)
    results = {"spectral_radius": rho, "curvature_1_per_m": kappa,
               "predicted_legacy_bias": bias.tolist(), "legacy_ey_bias_mm": float(bias[2]*1000)}
    for known in (False, True):
        observer.reset()
        x = np.zeros(4)
        for _ in range(100):
            observer.update(c @ x, 0.0, kappa if known else 0.0)
            x = observer.ad @ x + observer.ed.ravel()*kappa
        error = x - observer.state
        np.testing.assert_allclose(error, np.zeros(4) if known else bias, atol=1e-9)
        results["with_curvature" if known else "without_curvature"] = error.tolist()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("Observer / ZOH verification PASS")


if __name__ == "__main__":
    main()
