# Dinámica de aprendizaje en redes neuronales profundas con momento

Código para reproducir los resultados de la tesis de Licenciatura *Dinámica de
Aprendizaje en Redes Neuronales Profundas* (Instituto Balseiro). La tesis extiende
la teoría de campo medio dinámica (DMFT) de Bordelon y Pehlevan para redes anchas
al flujo de gradiente con momento, incluyendo un momento inicial aleatorio, y la
compara con redes simuladas.

El repositorio contiene solo código. No incluye los conjuntos de datos ni los
resultados: todos los resultados de la tesis se pueden regenerar con los scripts
de abajo.

## Conjuntos de datos

Se usan dos conjuntos públicos de imágenes. Ninguno se distribuye con este código.

| Conjunto | Archivos que se usan | Fuente |
|---|---|---|
| MNIST | entrenamiento (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, 60000 imágenes de 28x28 píxeles) y prueba (`t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`, 10000 imágenes) | http://yann.lecun.com/exdb/mnist/ (también con `torchvision.datasets.MNIST`) |
| CIFAR-10 | `data_batch_1` de la versión Python (10000 imágenes de 32x32x3 píxeles) | https://www.cs.toronto.edu/~kriz/cifar.html |

Los archivos, descomprimidos, van en

```
data/mnist/train-images-idx3-ubyte
data/mnist/train-labels-idx1-ubyte
data/mnist/t10k-images-idx3-ubyte
data/mnist/t10k-labels-idx1-ubyte
data/cifar10/data_batch_1
```

El conjunto de prueba de MNIST solo hace falta para los diagramas de fase del
Capítulo 5.

Cómo se eligen y preprocesan las imágenes (cantidad, clases, conversión a escala de
grises, etiquetas) está descripto en `common/README.md` y en el Apéndice B de la
tesis.

## Entornos

| Entorno | Para qué se usa | Archivo |
|---|---|---|
| `tesis-jax` | solver de la DMFT, simulación de redes, tiempos cortos (GPU) | `environments/jax.yml` |
| `tesis-pytorch` | diagramas de fase y barrido sobre la recta (GPU) | `environments/pytorch.yml` |
| `tesis-figures` | posprocesado y figuras (cualquier máquina) | `environments/figures.yml` |

Las versiones son las de las corridas de la tesis: Python 3.9, JAX 0.4.30 con CUDA
12, NumPy 2.0.2 y SciPy 1.13.1 para `tesis-jax`; Python 3.12, PyTorch 2.6.0 con
CUDA 11.8 y NumPy 1.26.4 para `tesis-pytorch`; y Python 3.12, NumPy 1.26.4, SciPy
1.13.1 y Matplotlib 3.9.2 para `tesis-figures`. La igualdad píxel por píxel de las
figuras depende de la versión de Matplotlib.

```bash
conda env create -f environments/jax.yml
conda env create -f environments/pytorch.yml
conda env create -f environments/figures.yml
```

Los scripts se corren desde la raíz del repositorio, por ejemplo
`python chapter4_dmft_vs_networks/compare.py ...`.

## Organización

| Carpeta | Contenido | Tesis |
|---|---|---|
| `common/` | datos, activaciones, simulación de redes | todos los capítulos |
| `dmft/` | solver de la DMFT con momento y caso lineal cerrado | Caps. 3 y 4 |
| `chapter4_dmft_vs_networks/` | DMFT frente a redes simuladas | Cap. 4, Ap. C |
| `chapter5_phase_diagrams/` | diagramas de fase y alineamiento en el régimen perezoso | Cap. 5, Ap. D |
| `chapter7_short_times/` | desarrollo a tiempos cortos frente a redes | Cap. 7, Ap. E |
| `cluster/` | scripts de SLURM de los barridos grandes (opcionales) | |

Cada carpeta tiene un `README.md` con una receta por script: qué hace, qué lee, qué
escribe, el comando exacto y qué figura de la tesis produce.

## Figuras

Cada figura sale de dos pasos, las corridas (en GPU) y el script de figuras (en
cualquier máquina). Los comandos completos, con los parámetros de cada corrida de
la tesis, están en el README de cada carpeta; la tabla indica dónde.

| Figura de la tesis | Corridas | Figura |
|---|---|---|
| 1.1, 1.2 | esquemas, no salen del código | |
| 4.1 a 4.3 | `chapter4_dmft_vs_networks/compare.py`, CIFAR-10, `gamma = 1` | `chapter4_dmft_vs_networks/figures.py figure1` |
| 4.4 | `compare.py`, `gamma = 1` y `gamma = 0.001` | `figures.py tau` |
| 4.5 | `compare.py`, `gamma = 1` | `figures.py momentum` |
| 4.6 | `compare.py`, `gamma = 0.001`, redes de `N = 24000` y DMFT | `figures.py lazy` |
| 4.7 | `compare.py`, `gamma = 0.001`, `tau = 1`, `c = 1`, varios `N` | `figures.py kick` |
| 4.8 | `compare.py --activation linear` y `linear.py` | `figures.py linear` |
| 5.1 a 5.4 | `chapter5_phase_diagrams/phase_diagram.py` | `chapter5_phase_diagrams/figures.py diagram` |
| 5.5 | `chapter5_phase_diagrams/lazy_line.py` | `figures.py lazy` |
| 5.6, 5.7 | `phase_diagram.py` en un punto y `lazy_line.py` | `figures.py cka` |
| 7.1 | `chapter7_short_times/psi_theory.py` y `measure_network.py` | `chapter7_short_times/figures.py psi` y `c1` |
| 7.2 | ídem | `figures.py independence` |
| 7.3 | ídem | `figures.py validity` |
| 7.4 | ídem | `figures.py spectrum` |
| 7.5 | ídem | `figures.py cka` |
| 7.6 | `psi_theory.py`, `measure_network.py` y `alpha_beta.py` | `figures.py beta` y `activation` |
| C.1 a C.3 | `chapter4_dmft_vs_networks/compare.py`, MNIST | `chapter4_dmft_vs_networks/figures.py figure1` |
| D.1 a D.5 | `chapter5_phase_diagrams/phase_diagram.py`, `N = 256` y `1024` | `chapter5_phase_diagrams/figures.py diagram` |
| E.1, E.2 | `psi_theory.py` y `measure_network.py`, MNIST | `chapter7_short_times/figures.py psi`, `c1` e `independence` con `--suffix _mnist` |
| E.3, E.4 | `alpha_beta.py` | `figures.py samples` y `n_images` |

Con los resultados de las corridas de la tesis, los scripts de figuras dan las
figuras de la tesis idénticas píxel por píxel.
