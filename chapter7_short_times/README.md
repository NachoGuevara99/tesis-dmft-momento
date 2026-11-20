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

```bash
python chapter7_short_times/psi_theory.py --dataset cifar10 --n 10 --N 1000 --depth 3 \
    --nonlin tanh --beta 0.8 --seeds 512 --out results/psi/cifar10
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

```bash
python chapter7_short_times/measure_network.py --dataset cifar10 --n 10 --N 4000 --depth 3 \
    --nonlin tanh --beta 0.8 --cs 1 --taus 1 --gamma 1e-3 --eta 1e-6 --seeds 64 \
    --t_max_tau 0.5 --out results/short_times/cifar10_N4000
```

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
