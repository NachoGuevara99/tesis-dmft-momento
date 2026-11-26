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

Las corridas de la tesis usan una carpeta por caso, `<raíz>/tau<tau>_c<c>`, con los
casos `(tau, c)` en {(0, 0)} y {1, 2, 5} x {0, 1, 5}. Los comandos suponen

```bash
R=results/dmft_vs_networks
C="0 0;1 0;1 1;1 5;2 0;2 1;2 5;5 0;5 1;5 5"
```

y cada uno se repite para cada caso, por ejemplo

```bash
echo "$C" | tr ';' '\n' | while read tau c; do
  python chapter4_dmft_vs_networks/compare.py --dataset cifar10 --gamma 1 --taus $tau --cs $c \
      --kernels all --out $R/cifar10_g1/tau${tau}_c${c}
done
```

| raíz | argumentos de `compare.py` además de `--taus`, `--cs` y `--out` | figuras |
|---|---|---|
| `$R/cifar10_g1` | `--dataset cifar10 --gamma 1 --kernels all` | 4.1 a 4.5 |
| `$R/mnist_g1` | `--dataset mnist --gamma 1 --kernels all`, casos (0, 0), (1, 0), (1, 1) | C.1 a C.3 |
| `$R/cifar10_g0.001` | `--dataset cifar10 --gamma 0.001 --kernels all` | 4.4, 4.6, 4.7 |
| `$R/lazy_N24000` | `--gamma 0.001 --widths 24000 --no_dmft` | 4.6 |
| `$R/lazy_dmft` | `--gamma 0.001 --alpha 0.01 --num_iter 1500 --widths 2 --seeds 0`, casos con `c > 0` | 4.6 |
| `$R/kick_N<N>` | `--gamma 0.001 --widths <N> --no_dmft`, solo (1, 1), `N` = 12000, 16000, 24000 | 4.7 |
| `$R/kick_dmft` | `--gamma 0.001 --alpha 0.01 --num_iter 750 --widths 2 --seeds 0 --kernels none`, solo (1, 1) | 4.7 |
| `$R/linear` | `--activation linear --scheme semi_implicit --dt_max 0.02 --kernel_stride 5 --no_dmft`, casos (0, 0), {1, 2, 5} x {0} y (1, 1), (1, 5) | 4.8 |

En `lazy_dmft` y `kick_dmft` la red de ancho 2 solo está para cumplir con el
formato, y la DMFT usa una mezcla más chica y más iteraciones que con `gamma = 1`.
En `kick_N<N>` la carpeta es la corrida misma (sin subcarpeta por caso).

Una corrida con DMFT de la tesis (1000 muestras, 50 iteraciones, `n_t = 100`)
tarda del orden de una hora y media en una GPU H100; las redes, unos minutos.

## linear.py

Sistema cerrado de la DMFT para redes lineales profundas (Sec. 3.7), sin muestrear,
para las corridas lineales de `compare.py`.

1. Lee `K^x` e `y` de `problem.npz` y `gamma`, `eta`, `T`, la profundidad, `dt` y
   los casos `(tau, c)` de `parameters.json` de la corrida de redes.
2. Para cada caso resuelve el sistema con `dmft.linear.solve_dmft_linear`, con
   mezcla `alpha = 0.3`, hasta que el cambio relativo de los kernels sea menor que
   `1e-8` (como máximo 500 iteraciones).
3. Compara la pérdida con la de las redes del ancho más grande, promediadas sobre
   semillas.

Escribe en `<corrida>/closed/` el archivo `closed.npz` (pérdida, residuo, historia
de la convergencia y los kernels `H`, `G`, `A`, `B`, uno de cada `--kernel_stride`
tiempos), `table.txt` y `parameters.json`. Si algún caso no converge, termina con
código de salida 2.

```bash
python chapter4_dmft_vs_networks/linear.py --runs $R/linear/tau*_c*
```

## figures.py

Figuras del Cap. 4 y del Ap. C, una subcomanda por figura. Lee las salidas de
`compare.py` y `linear.py` y escribe cada panel en png y pdf en `--out` (por
defecto `figures/chapter4`).

| subcomanda | figura | archivos |
|---|---|---|
| `figure1` | 4.1 a 4.3, C.1 a C.3 | `a_perdida` ... `i_convergencia_G`, los nueve paneles de una corrida |
| `tau` | 4.4 | `perdida_tau_c0_g1`, `perdida_tau_c0_g0.001`, `perdida_final_tau` |
| `momentum` | 4.5 | `barrido_c_tau<tau>` |
| `lazy` | 4.6 | `perezoso_red_tau<tau>`, `perezoso_dmft_tau<tau>` |
| `kick` | 4.7 | `patada_perdida`, `patada_pico` |
| `linear` | 4.8 | `lineal_tau_c0`, `lineal_c_tau1` |

`figure1` toma el caso cuyos kernels están guardados; `lazy` busca la DMFT de cada
caso en las raíces de `--dmft`, en orden, y `linear` busca las redes en las raíces
de `--networks`.

```bash
for caso in tau0_c0 tau1_c0 tau1_c1; do
  python chapter4_dmft_vs_networks/figures.py figure1 --run $R/cifar10_g1/$caso --out figures/chapter4/cifar10/$caso
  python chapter4_dmft_vs_networks/figures.py figure1 --run $R/mnist_g1/$caso --out figures/chapter4/mnist/$caso
done
python chapter4_dmft_vs_networks/figures.py tau --rich $R/cifar10_g1 --lazy $R/cifar10_g0.001
python chapter4_dmft_vs_networks/figures.py momentum --root $R/cifar10_g1
python chapter4_dmft_vs_networks/figures.py lazy --networks $R/lazy_N24000 --dmft $R/lazy_dmft $R/cifar10_g0.001
python chapter4_dmft_vs_networks/figures.py kick --networks $R/cifar10_g0.001/tau1_c1 $R/kick_N12000 \
    $R/kick_N16000 $R/kick_N24000 --dmft $R/kick_dmft
python chapter4_dmft_vs_networks/figures.py linear --networks $R/linear --closed $R/linear
```

Con los resultados de las corridas de la tesis, estos comandos dan las figuras de
la tesis idénticas píxel por píxel.
