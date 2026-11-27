# chapter5_phase_diagrams

Diagramas de fase en el plano `(gamma, eta)` y alineamiento con la tarea (Cap. 5 y
Ap. D). Redes en PyTorch, entrenadas sobre MNIST completo con SGD con momento por
lotes. Para los tamaños de la tesis hace falta una GPU.

## model.py

La red y las mediciones:

- `MLP`: capas ocultas `W x / sqrt(fan_in)` y lectura `W x / N`, todos los pesos
  `N(0, 1)`, salida dividida por `gamma` (la misma parametrización que
  `common.network`).
- `CenteredModel`: entrena sobre `f(theta) - f(theta(0))`.
- `cka_task`: CKA entre el kernel de la última capa oculta y el kernel de la tarea
  `Y = y y^T` (etiquetas one-hot).
- `index_stream`: los índices de todos los lotes, permutaciones al azar del conjunto
  de entrenamiento concatenadas.

## phase_diagram.py

Entrena todos los puntos de una grilla de `eta` y `gamma` y registra la accuracy de
prueba, la pérdida de prueba y el CKA.

1. Carga MNIST completo (`common.data.load_mnist`); el conjunto de sonda para el CKA
   son las primeras `probe_size` imágenes de prueba.
2. Para cada `(eta, gamma)`, `train_point` inicializa la red con la semilla `seed`
   (en float64 si `gamma < 0.01`), sortea los momentos iniciales `N(0, c)` y corre
   `T_steps` pasos de
   `P <- P + dt (-P - eta N grad L)/tau`, `W <- W + dt (P_viejo + P_nuevo)/2`
   (`midpoint`; también `explicit` y `semi_implicit`, y SGD sin momento con
   `tau = 0`), con `L` el error cuadrático medio sobre un lote de `batch_size`
   imágenes. En pasos espaciados logarítmicamente evalúa accuracy, pérdida y CKA. Un
   punto cuya pérdida deja de ser finita se marca como divergente.
3. Las filas de `eta` son independientes, así que la grilla se puede partir en
   `n_chunks` trabajos con `--chunk`.

Escribe `results_<etiqueta>.npz` (accuracy, CKA y pérdida finales en la grilla, y
sus trayectorias), `table_<etiqueta>.txt` y `parameters_<etiqueta>.json`.

```bash
python chapter5_phase_diagrams/phase_diagram.py --N 64 --nonlin tanh --c 0 --tau 1 --dt 0.1 \
    --eta_exp -10 10 41 --gamma_exp -5 5 21 --T_steps 5000 --chunk 0 --n_chunks 3 \
    --out results/diagrams/tau1_c0/N64
```

## lazy_line.py

Barrido en el momento inicial `c` sobre la recta `eta = gamma^2` (Sec. 5.3), con la
misma red, el mismo integrador y las mismas mediciones que los diagramas.

1. Arma los puntos `(gamma, eta = gamma^2, c)`, con `c = 0` más una grilla
   logarítmica (`--c_exp desde hasta cantidad`), y los reparte salteados entre
   `n_chunks` trabajos (`--chunk`), para que todos tarden parecido.
2. Entrena cada punto con `phase_diagram.train_point`.
3. Guarda los resultados después de cada punto.

Escribe `results_<etiqueta>.npz` (accuracy, CKA, pérdida de prueba y del lote en
los pasos medidos, y los valores finales de todos los puntos),
`table_<etiqueta>.txt` y `parameters_<etiqueta>.json`.

Las corridas de la tesis, con `gamma = 1e-3`, `tau = 1`, `dt = 0.1` y `10^7` pasos
(del orden de 3 horas por punto en una GPU H100):

```bash
for N in 64 1024; do
  for k in 0 1 2 3 4 5 6; do
    python chapter5_phase_diagrams/lazy_line.py --N $N --gammas 1e-3 --c_exp -4 1 6 --tau 1 \
        --dt 0.1 --T_steps 10000000 --chunk $k --n_chunks 7 --out results/lazy_line/N$N
  done
done
```

## figures.py

Figuras del Cap. 5 y del Ap. D. Lee las salidas de `phase_diagram.py` y de
`lazy_line.py` y escribe cada panel en png y pdf en `--out` (por defecto
`figures/chapter5`).

| subcomanda | figura | archivos |
|---|---|---|
| `diagram` | 5.1 a 5.4, D.1 a D.5 | un diagrama por llamada, con el nombre de `--name` |
| `lazy` | 5.5 | `cap5_accuracy_N<N>`, `cap5_pico_vs_c` |
| `cka` | 5.6, 5.7 | `cka_rico_perezoso`, `cka_tau`, `cka_c_<rico/perezoso>_N<N>` |

`diagram` junta los pedazos de la grilla de `eta`, y si recibe varias carpetas en
`--cases` las une en una sola grilla (el diagrama extendido). Como en Atanasov et
al., para cada `gamma` muestra solo las tres décadas de `eta` por debajo del mayor
`eta` a partir del cual ninguno diverge; el resto queda en negro.

### Corridas de la tesis

Todas con `--depth 3 --batch_size 128 --seed 0 --probe_size 200 --scheme midpoint
--dt 0.1`. Los diagramas usan la grilla `--eta_exp -10 10 41 --gamma_exp -5 5 21`,
`--T_steps 5000` y tres pedazos, y se guardan en
`results/diagrams/<raíz>/tau<tau>_c<c>/N<N>`:

| raíz | `--nonlin` | casos `(tau, c)` | `N` |
|---|---|---|---|
| `tanh` | `tanh` | (0, 0), (1, 0), (2, 0), (5, 0), (1, 0.001), (1, 1), (1, 5) | 64, 256, 1024 |
| `relu` | `relu` | (0, 0) | 64, 256, 1024 |
| `tanh_extA` | `tanh` | (0, 0), con `--eta_exp 10.5 20 20 --gamma_exp 4.5 5 2`, un pedazo | 64, 256, 1024 |
| `tanh_extB` | `tanh` | (0, 0), con `--eta_exp 5 22 35 --gamma_exp 5.5 10 10`, dos pedazos | 64, 256, 1024 |

```bash
D=results/diagrams
for N in 64 256 1024; do
  for k in 0 1 2; do
    python chapter5_phase_diagrams/phase_diagram.py --N $N --nonlin tanh --c 1 --tau 1 --dt 0.1 \
        --eta_exp -10 10 41 --gamma_exp -5 5 21 --T_steps 5000 --chunk $k --n_chunks 3 \
        --out $D/tanh/tau1_c1/N$N
  done
done
```

Las curvas del CKA son corridas de un solo punto, en el rico (`--eta_exp 0 0 1
--gamma_exp 0 0 1`) y en el perezoso (`--eta_exp -6 -6 1 --gamma_exp -3 -3 1`),
con `N` = 64 y 1024, hasta `t = 1e5` (`--T_steps 100000` con `tau = 0`, donde el
paso es `eta N grad L`, y `--T_steps 1000000` con `tau > 0`), en
`results/cka/<raíz>/tau<tau>_c<c>/N<N>`:

| raíz | punto | casos `(tau, c)` |
|---|---|---|
| `rich` | rico | (0, 0), (1, 0), (2, 0), (5, 0) |
| `lazy` | perezoso | (0, 0), (1, 0), (2, 0), (5, 0) |
| `rich_large_tau` | rico | (10, 0), (100, 0), (1000, 0) |
| `lazy_large_tau` | perezoso | (10, 0), (100, 0), (1000, 0) |
| `rich_c` | rico | (1, 0.001), (1, 1), (1, 10) |

El punto perezoso con momento inicial sale de las corridas de `lazy_line.py`.

### Figuras

```bash
D=results/diagrams
for caso in tau0_c0 tau1_c0 tau2_c0 tau5_c0 tau1_c0.001 tau1_c1 tau1_c5; do
  for N in 64 256 1024; do
    python chapter5_phase_diagrams/figures.py diagram --cases $D/tanh/$caso --N $N \
        --name diag_${caso/./p}_N$N
  done
done
for act in tanh relu; do
  for N in 64 256 1024; do
    python chapter5_phase_diagrams/figures.py diagram --cases $D/$act/tau0_c0 --N $N \
        --name ${act}_tau0_c0_N${N}_grande
  done
done
python chapter5_phase_diagrams/figures.py diagram --cases $D/tanh/tau0_c0 $D/tanh_extA/tau0_c0 \
    $D/tanh_extB/tau0_c0 --N 64 --name tanh_tau0_c0_N64_extendido_grande
python chapter5_phase_diagrams/figures.py lazy --root results/lazy_line
C=results/cka
python chapter5_phase_diagrams/figures.py cka --rich $C/rich --lazy $C/lazy \
    --rich_large_tau $C/rich_large_tau --lazy_large_tau $C/lazy_large_tau --rich_c $C/rich_c \
    --line results/lazy_line
```

Con los resultados de las corridas de la tesis, estos comandos dan los 38 paneles
de la tesis idénticos píxel por píxel.
