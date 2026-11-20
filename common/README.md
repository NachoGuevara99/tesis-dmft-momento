# common

Módulos que usan todos los capítulos.

## data.py

Arma los conjuntos de datos de la tesis a partir de los archivos de MNIST y CIFAR-10
(ver la sección Conjuntos de datos del README principal).

**Problemas binarios chicos** (Caps. 4 y 7, Aps. C y E). `build_problem` devuelve
las entradas `X` con forma `(D, n)`, las etiquetas `y` y el kernel de los datos
`K^x = X^T X / D`:

1. Toma `n/2` imágenes de cada una de dos clases.
   - MNIST, dígitos 0 y 1: elegidas al azar entre las 60000 imágenes de
     entrenamiento, con una semilla fija; los píxeles se dividen por 255, `D = 784`.
   - CIFAR-10, avión y automóvil de `data_batch_1`: con semilla 0, las primeras
     `n/2` imágenes de cada clase, como Bordelon y Pehlevan; con cualquier otra
     semilla, elegidas al azar. Se pasan a escala de grises con los pesos
     0.2989, 0.5870, 0.1140, `D = 1024`.
2. Solo MNIST: se resta el promedio de las `n` imágenes.
3. Se reescala para que el promedio de `X^2` sobre todas las entradas valga 1.
4. Etiquetas `-1` para la primera clase y `+1` para la segunda.

```python
from common.data import build_problem, save_problem
X, y, Kx = build_problem('cifar10', n=10, seed=0)
save_problem('results/mi_corrida', X, y, Kx, meta={'dataset': 'cifar10', 'n': 10})
```

`save_problem` y `load_problem` escriben y leen `problem.npz`, para que las redes
simuladas y el solver de la DMFT usen exactamente los mismos datos.

**MNIST completo** (Cap. 5). `load_mnist` devuelve las 60000 imágenes de
entrenamiento y las 10000 de prueba como filas de 784 valores, normalizadas como
`(x/255 - 0.1307)/0.3081` y centradas con la imagen promedio del entrenamiento, y
las etiquetas enteras.

```python
from common.data import load_mnist
X_train, y_train, X_test, y_test = load_mnist()
```

## activations.py

`get_activation(name, beta)` devuelve la activación y sus dos primeras derivadas,
que usan tanto las redes como el solver de la DMFT:

- `'tanh'`: `phi(h) = tanh(beta h)/beta`, con `beta = 0.8` salvo que se indique otra cosa;
- `'linear'`: `phi(h) = h`, para el caso lineal del Cap. 4;
- `'softplus'`: `phi(h) = sqrt(2)/beta log(1 + exp(beta h))`;
- `'relu'`: `phi(h) = sqrt(2) max(h, 0)`;
- `'erf'`: `phi(h) = erf(beta h/sqrt(2))`.

Los resultados de la tesis usan `tanh` y `linear`.

## network.py

Simula una red totalmente conectada con `L` capas ocultas de ancho `N` en la
parametrización de campo medio, entrenada con flujo de gradiente con momento (JAX,
float64). La usan los Caps. 4 y 7.

1. `init_network` sortea los pesos `W^l ~ N(0, 1)` y los momentos iniciales
   `P^l(0) ~ N(0, c)`, cada capa con su propia clave aleatoria.
2. `train` integra `tau theta'' + theta' = -eta N grad L` con paso `dt`:
   `P <- P + dt (-P - eta N grad L)/tau`, y después `W <- W + dt P_viejo`
   (`explicit`), `W <- W + dt P_nuevo` (`semi_implicit`) o
   `W <- W + dt (P_viejo + P_nuevo)/2` (`midpoint`). Con `tau = 0` integra el flujo
   de gradiente. La pérdida es `L = (1/2n) sum_mu (y_mu - f_mu)^2` y se entrena sobre
   `f(theta) - f(theta(0))`. Los pasos corren dentro de un `lax.scan` compilado; cada
   `save_every` pasos registra el residuo `y - f` y, si se pide, los campos `h`,
   `phi(h)`, `z`, `g` de cada capa oculta.
3. `empirical_kernel` arma con los campos de una capa el kernel de dos tiempos
   `K[t, mu, s, nu]`; con `phi(h^l)` da `Phi^l` y con `g^l` da `G^l`.
4. `kernel_alignment` es el coseno sin centrar entre dos kernels, con el que se
   compara la red con la DMFT.

```python
from common.data import build_problem
from common.network import train, empirical_kernel
X, y, Kx = build_problem('cifar10', n=10)
run = train(X, y, depth=3, N=1000, T=10, dt=0.1, eta=1.0, gamma=1.0, tau=1.0, c=1.0,
            scheme='explicit', seed=0, save_every=10)
Phi3 = empirical_kernel(run['phi'][2])
```

## plot_style.py

Estilo común de las figuras de la tesis (matplotlib, sin pantalla): tamaños de
letra y de líneas, el mapa de colores `coolwarm` de los kernels y los márgenes de
los paneles. `curve_axes` arma los ejes de un panel de curvas con esos márgenes, y
`save` guarda cada figura en png y en pdf con el mismo nombre.
