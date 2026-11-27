# chapter7_short_times

Desarrollo a tiempos cortos del kernel frente a redes simuladas (Cap. 7 y Ap. E).
JAX, float64.

## psi_theory.py

`Psi^L` teórica, el coeficiente de `c t^2` en el kernel de la última capa oculta
promediado sobre las inicializaciones (Cap. 6).

1. Arma los datos con `common.data.build_problem`.
2. Para cada semilla sortea los pesos iniciales con `common.network.init_network`
   (las mismas semillas que la medición en las redes, así que los pesos son idénticos).
3. Evalúa los cinco términos de `Psi^L` (`psi_one_network`) a partir de los kernels
   iniciales `Phi^{k-1}(0, 0)`, los jacobianos de cada capa `J^j` y los jacobianos
   entre capas `J^{L<-k}`; verifica que los términos 2 y 5 sean los transpuestos del
   1 y el 4.
4. Guarda los términos de cada semilla; su suma promediada sobre semillas es `Psi^L`.

Escribe `results.npz` (`terms` con forma `(semillas, 5, n, n)`, `psi`, los
autovalores del promedio y los datos) y `parameters.json`.

Las corridas de la tesis, con 1024 inicializaciones (512 en las de `beta` de
`alpha_beta.py`):

```bash
for d in cifar10 mnist; do
  python chapter7_short_times/psi_theory.py --dataset $d --n 10 --N 1000 --depth 3 \
      --nonlin tanh --beta 0.8 --seeds 1024 --out results/psi/$d
done
```

## measure_network.py

Cambio del kernel de la última capa oculta en redes simuladas, con la cuádrupla
antitética.

1. Para cada semilla sortea `W(0)` y `P(0)` con `common.network.init_network`.
2. Entrena cuatro redes con los signos `(+-P(0)) x (+-W^L(0))` (`run_signs`), flujo
   de gradiente con momento, esquema `midpoint`. En su promedio se cancelan
   exactamente el término lineal en `t` (impar en `P(0)`) y el del aprendizaje de
   características (impar en `W^L(0)`).
3. El paso es `dt <= min(tau/steps_per_tau, dt_sqrtc/sqrt(c_max))`, múltiplo del
   intervalo entre registros, así que todos los valores de `c` comparten los mismos
   instantes; las primeras `dt_check` semillas se repiten con `dt/2` para chequearlo.
4. Guarda `Phi^L(t, t) - Phi^L(0, 0)` de las cuatro corridas por separado, en
   instantes espaciados logarítmicamente hasta `t_max_tau * tau`.

Escribe `results.npz` (`dPhi_c<i>_tau<j>` con forma `(semillas, 4, instantes, n, n)`,
`Phi0_*`, `dt_check_*`, `t_tau<j>`) y `parameters.json`.

Cada corrida de la tesis es un punto `(gamma, N, tau, c)` con 64 semillas; por
ejemplo, la primera del punto `gamma = 1e-3`, `N = 1000`, `tau = 1`, `c = 0.01`:

```bash
python chapter7_short_times/measure_network.py --dataset cifar10 --n 10 --N 1000 --depth 3 \
    --nonlin tanh --beta 0.8 --cs 0.01 --taus 1 --gamma 1e-3 --eta 1e-6 --seeds 64 --seed0 0 \
    --out results/short_times/cifar10/g0.001/N1000/tau1_c0.01/run_00
```

Con `gamma = 1` se usa `--eta 1`. La grilla completa y la organización de las
carpetas están en la sección de `figures.py`.

Los dos scripts aceptan `--data_dir` si los archivos del conjunto de datos no están
en `data/`.

## analysis.py

Posprocesado de las mediciones de `measure_network.py` (numpy, corre en cualquier
máquina).

- `load_runs` junta los resultados de varias corridas que difieren solo en las
  semillas.
- `psi_at_tmin`: `Psi^L` de las redes en el primer instante guardado,
  `<dPhi(t_min)>/(c t_min^2)`, con su error estándar.
- `psi_extrapolated`: `Psi^L` de las redes en `t -> 0`. Para cada semilla y cada
  entrada ajusta `dPhi(t)/(c t^2)` con un polinomio en `t` (grado 4, o 3 si hay
  menos de 8 instantes) en los instantes con `t/tau <= 0.12` y
  `0.2 c m(t)^2 <= 0.005` (`extrapolation_times`), y toma la ordenada al origen.
- `c1_per_seed`: término lineal `C^(1)` de cada semilla. Toma la parte de la
  cuádrupla impar en `P(0)`, la ajusta con `a1 t + a2 t^2 + a3 t^3` para
  `t/tau <= 0.12` y devuelve `a1`.
- `validity`: error relativo de `<dPhi(t)>` contra `c t^2 Psi`, con la `Psi`
  extrapolada de las mismas redes y con la teórica, y `t_10`, el primer instante con
  error mayor que 0.1; `fit_validity` ajusta `eps ~ b t/tau + a c t^2`.
- `network_alignment`: alineamiento sin centrar (`KA`) y centrado (`CKA`) del
  kernel promediado sobre semillas y corridas, y `(A(t) - A(0))/(c t^2)` leído en
  `t_10` y en `t_10/2`.
- `theory_alpha`: coeficiente teórico `alpha = <Psi^L, dir>`, con
  `dir = (Y_hat - A(0) Phi0_hat)/|Phi0|` y `Phi0` de las redes, descompuesto por
  término.
- Los errores de las cantidades que salen del kernel promediado se estiman con
  jackknife en 32 bloques de semillas (`blocks`, `jackknife_error`).

## alpha_beta.py

Tabla del cambio inicial del alineamiento contra `beta` (Fig. 7.6 y Ap. E).

1. Recibe las salidas de `psi_theory.py`, una por `beta`, y las de
   `measure_network.py` del mismo `beta` (varias corridas del mismo `beta` se
   juntan con comas).
2. Para cada `beta` calcula el `alpha` de las redes (`network_alignment`) y el
   teórico (`theory_alpha`), sin centrar y centrados.

Escribe `table.txt` (una fila por conjunto de datos, `beta` y métrica),
`results.npz` (las curvas `(A(t) - A(0))/(c t^2)` y `A(t)` de las redes) y
`parameters.json`.

```bash
python chapter7_short_times/alpha_beta.py \
    --theory results/psi_beta/cifar10/beta0.1 results/psi_beta/cifar10/beta0.2 \
    --networks results/net_beta/cifar10/beta0.1 results/net_beta/cifar10/beta0.2 \
    --out results/alpha_beta/cifar10
```

## figures.py

Figuras del Cap. 7 y del Ap. E, una subcomanda por figura. Lee las salidas de
`psi_theory.py`, `measure_network.py` y `alpha_beta.py`, y escribe cada panel en
png y pdf en `--out`.

`--points` recibe una entrada por punto `(gamma, N, tau, c)` de
`measure_network.py`. Puede ser una corrida, una carpeta cuyas subcarpetas son
corridas del mismo punto con otras semillas, o varias corridas unidas con comas.
`gamma` y `N` se leen de `parameters.json`; `tau` y `c`, de `results.npz`.

| subcomanda | figura | archivos |
|---|---|---|
| `psi` | 7.1 a-d, E.1 a-d | `psi_teo`, `psi_red`, `psi_dif`, `psi_err_N` |
| `c1` | 7.1 e, E.1 e | `c1_N` |
| `independence` | 7.2, E.2 | `indep_entradas_N<N>`, `indep_dif` |
| `validity` | 7.3 | `val_crec_tau<tau>`, `val_err_t_tau<tau>` |
| `spectrum` | 7.4 | `esp_psi`, `esp_psi_perp` |
| `cka` | 7.5 | `cka_t_c_tau1`, `cka_coef_c_tau1` |
| `beta` | 7.6 a-b | `kappa_beta_cka_<datos>_N<N>` |
| `activation` | 7.6 c | `activacion_beta` |
| `samples` | E.3 | `muestras_<datos>` |
| `n_images` | E.4 | `n_<datos>` |

`psi`, `c1` e `independence` agregan `--suffix` a los nombres (`_mnist` en el
Ap. E). Las figuras del Cap. 7 son con CIFAR-10.

Los comandos de abajo suponen las corridas de `measure_network.py` ordenadas
como `results/short_times/<datos>/g<gamma>/N<N>/tau<tau>_c<c>/run_<k>`, con
`gamma` en {1, 0.001}, `N` en {1000, 4000, 8000, 16000}, `tau` en {1, 2, 5} y
`c` en {0.01, 0.1, 1, 2, 5, 10}. Las corridas de un mismo punto difieren solo en
`--seed0`, y `run_<k>` empieza donde termina `run_<k-1>`.

```bash
S=results/short_times/cifar10
python chapter7_short_times/figures.py psi --theory results/psi/cifar10 --points $S/g*/N*/tau*_c*
python chapter7_short_times/figures.py c1 --points $S/g0.001/N*/tau1_c1
python chapter7_short_times/figures.py independence --theory results/psi/cifar10 --points $S/g*/N*/tau*_c*
python chapter7_short_times/figures.py validity --theory results/psi/cifar10 \
    --points $S/g0.001/N4000/tau1_c0.1 $S/g0.001/N4000/tau1_c1 $S/g0.001/N4000/tau1_c10 \
             $S/g0.001/N4000/tau5_c0.1 $S/g0.001/N4000/tau5_c1 $S/g0.001/N4000/tau5_c10
python chapter7_short_times/figures.py spectrum --theory results/psi/cifar10 --points $S/g0.001/N16000/tau1_c1
python chapter7_short_times/figures.py cka --theory results/psi/cifar10 \
    --points $S/g0.001/N4000/tau1_c1/run_00,$S/g0.001/N4000/tau1_c1/run_01 \
             $S/g0.001/N4000/tau1_c5 $S/g0.001/N4000/tau1_c10

M=results/short_times/mnist
python chapter7_short_times/figures.py psi --theory results/psi/mnist --points $M/g*/N*/tau*_c* \
    --suffix _mnist --n_map 4000
python chapter7_short_times/figures.py c1 --points $M/g0.001/N1000/tau1_c1 $M/g0.001/N4000/tau1_c1 --suffix _mnist
python chapter7_short_times/figures.py independence --theory results/psi/mnist --points $M/g*/N*/tau*_c* \
    --suffix _mnist --n_entries 1000 4000
```

En la tesis, `cka` usa en `c = 1` solo las dos primeras corridas (semillas 0 a
127), y `c1` con MNIST solo `N = 1000` y `4000`. Con todas las corridas las
figuras cambian poco: en la 7.5 b, la curva de `c = 1` arranca en -0.035 en vez
de -0.044 (la teoría da -0.040).

Las figuras de `alpha` contra `beta` leen las tablas de `alpha_beta.py`. Cada
tabla sale de una sola llamada con las corridas de CIFAR-10 y de MNIST, y
`--dataset` elige las filas. Los comandos suponen `results/alpha_beta/n10_s<s>`
para `n = 10` y la semilla de datos `s` (de 0 a 10), y
`results/alpha_beta/n<n>_s0` para `n` en {20, 40, 80}.

```bash
A=results/alpha_beta
python chapter7_short_times/figures.py beta --table $A/n10_s0/table.txt --dataset cifar10
python chapter7_short_times/figures.py beta --table $A/n10_s0/table.txt --dataset mnist
python chapter7_short_times/figures.py activation
python chapter7_short_times/figures.py samples --tables $A/n10_s{0..10}/table.txt --dataset mnist
python chapter7_short_times/figures.py samples --tables $A/n10_s{0..10}/table.txt --dataset cifar10
python chapter7_short_times/figures.py n_images --tables $A/n{10,20,40,80}_s0/table.txt --ns 10 20 40 80 \
    --dataset mnist --legend
python chapter7_short_times/figures.py n_images --tables $A/n{10,20,40,80}_s0/table.txt --ns 10 20 40 80 \
    --dataset cifar10
```

Con los resultados de las corridas de la tesis, estos comandos dan las figuras
de la tesis idénticas píxel por píxel.
