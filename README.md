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
| JAX | solver de la DMFT, simulación de redes, tiempos cortos | `environments/jax.yml` |
| PyTorch | diagramas de fase (SGD con momento por lotes) | `environments/pytorch.yml` |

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

| Figura de la tesis | Comando |
|---|---|
| (se completa capítulo por capítulo) | |
