# dmft

Solver de la DMFT con momento (Cap. 3 de la tesis), con el procedimiento de Monte
Carlo alternado de Bordelon y Pehlevan. JAX, float64.

Los kernels se guardan en una grilla temporal como arreglos `(n_t, n, n_t, n)`,
indexados `K[t, mu, s, nu]`. Por capa se guardan en listas de largo `L + 1`:
`Phi[l] = Phi^l` (con `Phi[0] = K^x`), `G[l] = G^{l+1}` (con `G[L] = 1`),
`A[l] = A^l` (con `A[0] = 0`) y `B[l] = B^l` (con `B[L] = 0`).

## solver.py

`solve_dmft` devuelve los parámetros de orden y el residuo `y - f(t)`:

1. Arranca de los kernels de la red sin entrenar, constantes en `(t, s)`
   (`initial_kernels`), y de `A = B = 0`.
2. Integra la ecuación de la salida con los kernels actuales (`output.solve_residual`).
3. Para cada capa oculta `l = 1..L`:
   1. sortea `samples` campos gaussianos `u^l` con covarianza `kappa Phi^{l-1}` y
      `r^l` con covarianza `kappa G^{l+1}` (`fields.sample_field`);
   2. calcula los campos `h^l` y `z^l` (`fields.solve_fields`);
   3. estima `Phi^l = <phi(h) phi(h)>` y `G^l = <g g>` sobre las muestras;
   4. calcula las respuestas `A^l` y `B^{l-1}` a partir de los jacobianos de las
      ecuaciones de los campos (`responses.solve_responses`).
4. Mezcla con la iteración anterior, `X <- alpha X_nuevo + (1 - alpha) X_viejo`, y
   vuelve al paso 2, `num_iter` veces.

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

`hidden_layers(res['Phi'], 'Phi')` y `hidden_layers(res['G'], 'G')` devuelven los
kernels de las capas ocultas `1..L`, en el mismo orden que los campos de
`common.network`.

## momentum_kernels.py

Las funciones del tiempo a través de las cuales entra el momento en las ecuaciones:
`m(t) = tau (1 - exp(-t/tau))`, `kappa(t, s) = 1 + c m(t) m(s)`, su derivada
`d_t kappa`, el núcleo de memoria `M(t, s) = 1 - exp((s - t)/tau)` y el peso
`exp((s - t)/tau)/tau` de la historia del error en la ecuación de la salida. Todas
son causales (nulas para `s > t`) salvo `kappa`.

## fields.py

Ecuaciones de los campos de una capa. `sample_field` sortea `u = v + sqrt(c) m(t) w`
con `v, w` independientes de covarianza `Phi`, que tiene covarianza `kappa Phi`.
`operators` arma los términos de respuesta y de aprendizaje; `solve_fields` itera
`h = u + Op_h g`, `z = r + Op_z phi(h)` hasta que el cambio relativo baja de `tol`.

## responses.py

`solve_responses` deriva las ecuaciones de los campos respecto de `u` y `r` y
resuelve por punto fijo el sistema lineal de los jacobianos, por lotes de muestras.
Los jacobianos son discretos, así que `A` y `B` ya incluyen el factor `dt`.

## linear.py

DMFT cerrada de una red lineal profunda, `phi(h) = h` (Sec. 3.7 de la tesis). Los
campos son lineales en los campos gaussianos, así que los parámetros de orden se
obtienen sin muestrear:

1. Arranca de `H^l = K^x`, `G^l = 1` (exactos en la inicialización) y `A = B = 0`.
2. Integra la ecuación de la salida con los kernels actuales.
3. Para cada capa escribe los operadores `C = Op_h` y `D = Op_z` de
   `fields.operators` como matrices `(n n_t, n n_t)` y calcula
   `A^l = (I - CD)^{-1} C`, `B^{l-1} = (I - DC)^{-1} D` y los kernels `H^l`, `G^l`
   (`linear_layer`); las inversas se obtienen resolviendo sistemas lineales.
4. Mezcla con la iteración anterior y repite hasta que el cambio relativo de los
   kernels baja de `tol`.

```python
from common.data import build_problem
from dmft.linear import solve_dmft_linear
X, y, Kx = build_problem('cifar10', n=10)
res = solve_dmft_linear(Kx, y, depth=3, T=10, dt=0.02, eta=1.0, gamma=1.0, tau=1.0, c=1.0,
                        num_iter=500, alpha=0.3, tol=1e-8)
```

El resultado tiene las mismas claves que el de `solve_dmft`, con `res['Phi'][l] = H^l`.

## output.py

`solve_residual` integra la ecuación de la salida con pasos de Euler, con el término
del NTK actuando sobre la historia del error y el término de deformación debido al
momento inicial. `loss` es `(1/n) sum_mu R_mu(t)^2`.
