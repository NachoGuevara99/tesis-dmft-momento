# Learning dynamics in deep neural networks with momentum

Code to reproduce the results of the Licenciatura thesis *Dinámica de Aprendizaje
en Redes Neuronales Profundas* (Instituto Balseiro). The thesis extends the
dynamical mean field theory (DMFT) of Bordelon and Pehlevan for wide neural
networks to gradient flow with momentum, including a random initial momentum,
and compares it with simulated networks.

The repository contains code only. Datasets and results are not included; every
result in the thesis can be regenerated with the scripts below.

## Datasets

Two public image datasets are used. Neither is distributed with this code.

| Dataset | Files used | Source |
|---|---|---|
| MNIST | training set (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, 60000 images of 28x28 pixels) and test set (`t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`, 10000 images) | http://yann.lecun.com/exdb/mnist/ (also available through `torchvision.datasets.MNIST`) |
| CIFAR-10 | `data_batch_1` of the Python version (10000 images of 32x32x3 pixels) | https://www.cs.toronto.edu/~kriz/cifar.html |

Place the uncompressed files as

```
data/mnist/train-images-idx3-ubyte
data/mnist/train-labels-idx1-ubyte
data/mnist/t10k-images-idx3-ubyte
data/mnist/t10k-labels-idx1-ubyte
data/cifar10/data_batch_1
```

The MNIST test set is only needed for the phase diagrams of Chapter 5.

How the images are selected and preprocessed (number of samples, classes,
grayscale conversion, labels) is described in `common/README.md` and in
Appendix B of the thesis.

## Environments

| Environment | Used for | File |
|---|---|---|
| JAX | DMFT solver, network simulations, short-time analysis | `environments/jax.yml` |
| PyTorch | phase diagrams (mini-batch SGD with momentum) | `environments/pytorch.yml` |

## Layout

| Folder | Contents | Thesis |
|---|---|---|
| `common/` | data loading, activations, network simulation, run logging | all chapters |
| `dmft/` | DMFT solver with momentum and the closed linear case | Ch. 3, 4 |
| `chapter4_dmft_vs_networks/` | DMFT against simulated networks | Ch. 4, App. C |
| `chapter5_phase_diagrams/` | phase diagrams and lazy-regime alignment | Ch. 5, App. D |
| `chapter7_short_times/` | short-time expansion against networks | Ch. 7, App. E |
| `cluster/` | SLURM scripts used for the large sweeps (optional) | |

Each folder has a `README.md` with one recipe per script: what it does, what it
reads, what it writes, the exact command and which figure of the thesis it
produces.

## Figures

| Thesis figure | Command |
|---|---|
| (filled in chapter by chapter) | |
