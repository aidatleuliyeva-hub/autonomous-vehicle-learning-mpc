"""New illustrative QPs, not the unrecovered historical Fig. 3 data."""
import argparse
import json
from pathlib import Path

import numpy as np
from src.models.vehicle_parameters import VehicleParameters
from src.models.linear_bicycle import LinearBicycleModel
from src.controllers.mpc_controller import MPCController


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/revision/preview.json"))
    args = p.parse_args()
    params = VehicleParameters(longitudinal_speed=14.5,
        max_steering_angle=np.deg2rad(12), max_steering_rate=np.deg2rad(60))
    mpc = MPCController(model=LinearBicycleModel(params), prediction_horizon=30)
    a, b = np.zeros(30), np.zeros(30)
    b[1:5] = 0.015 * np.sin(np.pi * np.arange(1, 5) / 5)
    sparse = [0, 5, 10, 20]
    np.testing.assert_array_equal(a[sparse], b[sparse])
    u1 = mpc.control(np.zeros(4), 0.0, a)
    u2 = mpc.control(np.zeros(4), 0.0, b)
    diff = float(abs(np.rad2deg(u1-u2)))
    assert diff > 1e-3
    probes = []
    for prev in [0.0, np.deg2rad(12)]:
        for ey in [-4.0, 4.0]:
            cmd = mpc.control(np.array([0., 0., ey, 0.]), prev, a)
            assert abs(cmd) <= params.max_steering_angle + 1e-4
            assert abs(cmd-prev) <= params.max_steering_rate * 0.05 + 1e-4
            probes.append(dict(previous_deg=float(np.rad2deg(prev)),
                               ey_m=ey, command_deg=float(np.rad2deg(cmd))))
    result = dict(provenance="NEW illustrative QPs (not historical report samples)",
        sparse_indices=sparse, first_input_a_deg=float(np.rad2deg(u1)),
        first_input_b_deg=float(np.rad2deg(u2)), difference_deg=diff,
        irreducible_worst_case_bound_deg=diff/2, probes=probes,
        preview_a=a.tolist(), preview_b=b.tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("Preview and steering constraints demonstration PASS")


if __name__ == "__main__":
    main()
