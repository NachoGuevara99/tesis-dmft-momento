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
