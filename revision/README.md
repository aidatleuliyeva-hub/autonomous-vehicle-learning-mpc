# Professor revision — reconstructed release (2026-12-18)

This is an independent reconstruction from verified baseline
`e0876655688d60a4d3d0ba93237389dfc1873376` and surviving STAGE-010–013
documents. It is **not** the original lost STAGE-010 source archive.

## Reproduce

From the repository root, use the existing Python 3.11 virtual environment:
```sh
python -m pip check
python -m revision.reproduce_revision
python -m revision.reproduce_revision --relu
# Optional: regenerates data/models only in a separate output copy
python -m revision.reproduce_revision --relu --full
```
Each run creates a unique results/revision/ directory with logs, environment,
observer evidence, new illustrative QP evidence, and LOSO fold/prediction/summary
CSV files. The default excludes the slower ReLU fit. No threshold for ML
superiority is imposed. An optional full run is not an exact reproduction of
Tables V–VII.

## Observer (Eq. 33)
The known curvature input E_d kappa is now included in StateObserver.update.
Curvature is in 1/m and defaults to 0. The two original steering/measurement
arguments still work. The true-minus-estimate error with correctly supplied
curvature obeys e_next=(A_d-LC)e; without it the constant-curvature steady bias
is (I-A_d+LC)^(-1) E_d kappa. The nominal spectral radius is 0.55.
The observer is still separate from learning/MPC simulations; they use state
values from the simulator. No new closed-loop architecture is claimed.

## Grouped evaluation
The actual committed CSV contains 1305 rows from five scenarios. The
reconstruction uses nested LOSO, train-only standardization, fixed Ridge alpha
0.01, ELM grid and optional ReLU L-BFGS grid (seed 42, max_iter 500).
Grid and normalized error selection are explicitly documented reconstruction
choices, not recovered historical settings. Projected steering is constrained
against the recorded teacher previous steering (12 degrees, 3 degrees/sample);
this is an offline one-step constraint check, not closed-loop safety.
Pooled RMSE is computed across all held-out rows; units are mm/mrad/deg.
ReLU convergence warnings are recorded. BLAS, library versions and numerical
rounding may affect results; timings and exact ReLU values are not portable.

## Scope / missing source
The previous 18 trajectory configurations, 432 static QP instances, expanded
training scripts, model checkpoint files and extended closed-loop runner were
not available in surviving inputs. Their recorded results remain historical,
not newly reproduced. The corrected report's data-availability sentence about
all extended evaluation scripts must be qualified until those original sources
are restored. The new preview demonstration is an illustration, not the data
behind Fig. 3 or 9–11. The full baseline experiments remain unchanged.
No measurement noise was added to the committed learning CSV; the standalone
observer demonstration DOES simulate measurement noise. Simulation only.
