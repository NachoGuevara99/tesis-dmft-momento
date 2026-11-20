# chapter7_short_times

Short-time expansion of the kernel against simulated networks (Chapter 7 and
Appendix E). JAX, float64.

## psi_theory.py

Theoretical `Psi^L`, the coefficient of `c t^2` in the kernel of the last hidden
layer averaged over initializations (Chapter 6).

1. Build the data with `common.data.build_problem`.
2. For each seed, draw the initial weights with `common.network.init_network`
   (the same seeds as the network measurement, so the weights are identical).
3. Evaluate the five terms of `Psi^L` (`psi_one_network`) from the initial
   kernels `Phi^{k-1}(0, 0)`, the layer Jacobians `J^j` and the Jacobians between
   layers `J^{L<-k}`; check that terms 2 and 5 are the transposes of 1 and 4.
4. Save the terms of every seed; their sum averaged over seeds is `Psi^L`.

Writes `results.npz` (`terms` with shape `(seeds, 5, n, n)`, `psi`, the
eigenvalues of the mean and the data) and `parameters.json`.

```bash
python chapter7_short_times/psi_theory.py --dataset cifar10 --n 10 --N 1000 --depth 3 \
    --nonlin tanh --beta 0.8 --seeds 512 --out results/psi/cifar10
```

## measure_network.py

Change of the kernel of the last hidden layer in simulated networks, with the
antithetic quadruple.

1. For each seed, draw `W(0)` and `P(0)` with `common.network.init_network`.
2. Train four networks with the signs `(+-P(0)) x (+-W^L(0))` (`run_signs`),
   gradient flow with momentum, `midpoint` scheme. In their average the term linear
   in `t` (odd in `P(0)`) and the feature-learning term (odd in `W^L(0)`) cancel
   exactly.
3. The step is `dt <= min(tau/steps_per_tau, dt_sqrtc/sqrt(c_max))`, a multiple
   of the record interval, so all values of `c` share the same times; the first
   `dt_check` seeds are repeated with `dt/2` to check it.
4. Save `Phi^L(t, t) - Phi^L(0, 0)` of the four runs separately, at log-spaced
   times up to `t_max_tau * tau`.

Writes `results.npz` (`dPhi_c<i>_tau<j>` with shape `(seeds, 4, times, n, n)`,
`Phi0_*`, `dt_check_*`, `t_tau<j>`) and `parameters.json`.

```bash
python chapter7_short_times/measure_network.py --dataset cifar10 --n 10 --N 4000 --depth 3 \
    --nonlin tanh --beta 0.8 --cs 1 --taus 1 --gamma 1e-3 --eta 1e-6 --seeds 64 \
    --t_max_tau 0.5 --out results/short_times/cifar10_N4000
```

Both scripts take `--data_dir` when the dataset files are not in `data/`.
