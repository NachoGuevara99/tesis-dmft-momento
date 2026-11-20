# dmft

Solver of the DMFT with momentum (Chapter 3 of the thesis), following the
alternating Monte Carlo procedure of Bordelon and Pehlevan. JAX, float64.

Kernels are stored on a time grid as arrays `(n_t, n, n_t, n)`, indexed
`K[t, mu, s, nu]`. Per layer they are kept in lists of length `L + 1`:
`Phi[l] = Phi^l` (with `Phi[0] = K^x`), `G[l] = G^{l+1}` (with `G[L] = 1`),
`A[l] = A^l` (with `A[0] = 0`) and `B[l] = B^l` (with `B[L] = 0`).

## solver.py

`solve_dmft` returns the order parameters and the residual `y - f(t)`:

1. Start from the kernels of the untrained network, constant in `(t, s)`
   (`initial_kernels`), and `A = B = 0`.
2. Integrate the output equation with the current kernels (`output.solve_residual`).
3. For each hidden layer `l = 1..L`:
   1. draw `samples` Gaussian fields `u^l` with covariance `kappa Phi^{l-1}` and
      `r^l` with covariance `kappa G^{l+1}` (`fields.sample_field`);
   2. solve the field equations for `h^l` and `z^l` by fixed-point iteration
      (`fields.solve_fields`);
   3. estimate `Phi^l = <phi(h) phi(h)>` and `G^l = <g g>` over the samples;
   4. compute the response kernels `A^l` and `B^{l-1}` from the Jacobians of the
      field equations (`responses.solve_responses`).
4. Mix with the previous iteration, `X <- alpha X_new + (1 - alpha) X_old`, and go
   back to step 2, `num_iter` times.

```python
from common.data import build_problem
from common.activations import get_activation
from dmft.solver import solve_dmft
from dmft.output import loss
X, y, Kx = build_problem('cifar10', n=10)
phi, dphi, ddphi = get_activation('tanh', 0.8)
res = solve_dmft(Kx, y, depth=3, T=10, dt=0.1, eta=1.0, gamma=1.0, tau=1.0, c=1.0,
                 phi=phi, dphi=dphi, ddphi=ddphi, samples=1000, num_iter=50, alpha=0.15)
L_t = loss(res['R'])
```

`hidden_layers(res['Phi'], 'Phi')` and `hidden_layers(res['G'], 'G')` return the
kernels of the hidden layers `1..L`, in the same order as the fields of
`common.network`.

## momentum_kernels.py

The functions of time through which momentum enters the equations:
`m(t) = tau (1 - exp(-t/tau))`, `kappa(t, s) = 1 + c m(t) m(s)`, its derivative
`d_t kappa`, the memory kernel `M(t, s) = 1 - exp((s - t)/tau)` and the weight
`exp((s - t)/tau)/tau` of the error history in the output equation. All are causal
(zero for `s > t`) except `kappa`.

## fields.py

Field equations of one layer. `sample_field` draws `u = v + sqrt(c) m(t) w` with
`v, w` independent with covariance `Phi`, which has covariance `kappa Phi`.
`operators` builds the response and learning terms; `solve_fields` iterates
`h = u + Op_h g`, `z = r + Op_z phi(h)` until the relative change is below `tol`.

## responses.py

`solve_responses` differentiates the field equations with respect to `u` and `r`
and solves the resulting linear system for the Jacobians by fixed-point
iteration, in batches of samples. The Jacobians are discrete, so `A` and `B`
already include the factor `dt`.

## linear.py

Closed DMFT of a deep linear network, `phi(h) = h` (Section 3.7 of the thesis).
The fields are linear in the Gaussian fields, so the order parameters follow
without sampling:

1. Start from `H^l = K^x`, `G^l = 1` (exact at initialization) and `A = B = 0`.
2. Integrate the output equation with the current kernels.
3. For each layer, write the operators `C = Op_h` and `D = Op_z` of
   `fields.operators` as `(n n_t, n n_t)` matrices and compute
   `A^l = (I - CD)^{-1} C`, `B^{l-1} = (I - DC)^{-1} D` and the kernels `H^l`, `G^l`
   (`linear_layer`); the inverses are obtained by solving linear systems.
4. Mix with the previous iteration and repeat until the relative change of the
   kernels is below `tol`.

```python
from common.data import build_problem
from dmft.linear import solve_dmft_linear
X, y, Kx = build_problem('cifar10', n=10)
res = solve_dmft_linear(Kx, y, depth=3, T=10, dt=0.02, eta=1.0, gamma=1.0, tau=1.0, c=1.0,
                        num_iter=500, alpha=0.3, tol=1e-8)
```

The result has the same keys as `solve_dmft`, with `res['Phi'][l] = H^l`.

## output.py

`solve_residual` integrates the output equation, with the NTK term acting on the
error history and the deformation term driven by the initial momentum, using
Euler steps. `loss` is `(1/n) sum_mu R_mu(t)^2`.
