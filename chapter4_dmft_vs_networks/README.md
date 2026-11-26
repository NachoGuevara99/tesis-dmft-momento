# chapter4_dmft_vs_networks

DMFT con momento frente a redes simuladas (Cap. 4 y Ap. C). JAX, float64.

## compare.py

Resuelve la DMFT y entrena redes con los mismos parámetros, el mismo paso y el
mismo esquema de integración (Euler explícito en los dos), de modo que la
diferencia entre ambas es de ancho finito y no de discretización.

1. Arma los datos con `common.data.build_problem` y los guarda en `problem.npz`.
2. Para cada caso `(tau, c)`, con `dt = min(tau/10, 0.1)` (sin el caso `tau = 0`,
   `c > 0`, en el que `c` no actúa):
   - resuelve la DMFT con `dmft.solver.solve_dmft` y mide la oscilación del punto
     fijo en las últimas cinco iteraciones;
   - entrena redes centradas de cada ancho y semilla con
     `common.network.train`, y recorta su pérdida a los instantes del solver;
   - calcula, por ancho, `err_ind = RMS(L_red - L_dmft)/RMS(L_dmft)` para cada
     semilla, `err_mean` con las semillas promediadas, y el coseno entre los
     kernels `Phi^l` y `G^l` de la teoría y de la red, capa por capa.
3. Con `--no_dmft` solo entrena las redes (redes lineales y régimen perezoso).

Escribe `comparison.npz` (pérdidas, residuo, historia del punto fijo, alineamientos,
preactivaciones en `t = 0` y `t = T`, y los kernels `Phi`, `G`, `A`, `B` de la
teoría y `Phi`, `G` de una red del ancho más grande, si se piden con `--kernels`),
`table.txt` y `parameters.json`.

Las corridas de la tesis usan una carpeta por caso. Figuras 4.1 a 4.5 (CIFAR-10) y
C.1 a C.3 (MNIST, con `--dataset mnist`):

```bash
for tc in "0 0" "1 0" "1 1" "1 5" "2 0" "2 1" "2 5" "5 0" "5 1" "5 5"; do
  set -- $tc
  python chapter4_dmft_vs_networks/compare.py --dataset cifar10 --gamma 1 --taus $1 --cs $2 \
      --kernels all --out results/dmft_vs_networks/cifar10_g1/tau$1_c$2
done
```

Régimen perezoso (figuras 4.4 y 4.6): lo mismo con `--gamma 0.001`, y las redes de
ancho `N = 24000` sin la DMFT,

```bash
python chapter4_dmft_vs_networks/compare.py --dataset cifar10 --gamma 0.001 --taus 1 --cs 1 \
    --widths 24000 --no_dmft --out results/dmft_vs_networks/lazy_N24000/tau1_c1
```

para cada caso `(tau, c)`. La DMFT del régimen perezoso con momento inicial
(figura 4.6) se resuelve con una mezcla más chica y más iteraciones,
`--alpha 0.01 --num_iter 1500 --widths 2 --seeds 0` (la red de ancho 2 no se usa).
Figura 4.7: `--taus 1 --cs 1 --no_dmft` con `--widths 12000`, `16000` y `24000`.
Figura 4.8 (redes lineales): `--activation linear --dt_max 0.02 --kernel_stride 5
--no_dmft` para cada caso, y la teoría con `linear.py`.

Una corrida con DMFT de la tesis (1000 muestras, 50 iteraciones, `n_t = 100`)
tarda del orden de una hora y media en una GPU H100; las redes, unos minutos.
