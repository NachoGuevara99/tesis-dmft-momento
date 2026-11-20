# common

Modules shared by all chapters.

## data.py

Builds the datasets used in the thesis from the raw MNIST and CIFAR-10 files
(see the Datasets section of the main README).

**Small binary problems** (Chapters 4 and 7, Appendices C and E). `build_problem`
returns the inputs `X` with shape `(D, n)`, the labels `y` and the data kernel
`K^x = X^T X / D`:

1. Take `n/2` images of each of two classes.
   - MNIST, digits 0 and 1: chosen at random among the 60000 training images,
     with a fixed seed; pixels divided by 255, `D = 784`.
   - CIFAR-10, airplane and automobile from `data_batch_1`: with seed 0, the
     first `n/2` images of each class, as in Bordelon and Pehlevan; any other
     seed chooses them at random. Converted to grayscale with weights
     0.2989, 0.5870, 0.1140, `D = 1024`.
2. MNIST only: subtract the mean of the `n` images.
3. Rescale so that the mean of `X^2` over all entries is 1.
4. Labels `-1` for the first class and `+1` for the second.

```python
from common.data import build_problem, save_problem
X, y, Kx = build_problem('cifar10', n=10, seed=0)
save_problem('results/my_run', X, y, Kx, meta={'dataset': 'cifar10', 'n': 10})
```

`save_problem` and `load_problem` write and read `problem.npz`, so that the
simulated networks and the DMFT solver use exactly the same data.

**Full MNIST** (Chapter 5). `load_mnist` returns the 60000 training and 10000 test
images as rows of 784 values, normalized as `(x/255 - 0.1307)/0.3081` and centered
with the mean training image, and the integer labels.

```python
from common.data import load_mnist
X_train, y_train, X_test, y_test = load_mnist()
```

## activations.py

`get_activation(name, beta)` returns the activation and its first two
derivatives, used both by the networks and by the DMFT solver:

- `'tanh'`: `phi(h) = tanh(beta h)/beta`, with `beta = 0.8` unless stated otherwise;
- `'linear'`: `phi(h) = h`, for the linear case of Chapter 4;
- `'softplus'`: `phi(h) = sqrt(2)/beta log(1 + exp(beta h))`;
- `'relu'`: `phi(h) = sqrt(2) max(h, 0)`;
- `'erf'`: `phi(h) = erf(beta h/sqrt(2))`.

The thesis results use `tanh` and `linear`.

## network.py

Simulates a fully connected network with `L` hidden layers of width `N` in the
mean-field parametrization, trained with gradient flow with momentum (JAX, float64).
Used in Chapters 4 and 7.

1. `init_network` draws the weights `W^l ~ N(0, 1)` and the initial momenta
   `P^l(0) ~ N(0, c)`, each layer with its own random key.
2. `train` integrates `tau theta'' + theta' = -eta N grad L` with step `dt`:
   `P <- P + dt (-P - eta N grad L)/tau`, then `W <- W + dt P_old` (`explicit`)
   or `W <- W + dt (P_old + P_new)/2` (`midpoint`). With `tau = 0` it integrates
   gradient flow. The loss is `L = (1/2n) sum_mu (y_mu - f_mu)^2`, and training is
   done on `f(theta) - f(theta(0))`. Steps run inside a compiled `lax.scan`; every
   `save_every` steps it records the residual `y - f` and, optionally, the fields
   `h`, `phi(h)`, `z`, `g` of every hidden layer.
3. `empirical_kernel` turns the fields of one layer into the two-time kernel
   `K[t, mu, s, nu]`; `phi(h^l)` gives `Phi^l` and `g^l` gives `G^l`.
4. `kernel_alignment` is the uncentered cosine between two kernels, used to
   compare the network with the DMFT.

```python
from common.data import build_problem
from common.network import train, empirical_kernel
X, y, Kx = build_problem('cifar10', n=10)
run = train(X, y, depth=3, N=1000, T=10, dt=0.1, eta=1.0, gamma=1.0, tau=1.0, c=1.0,
            scheme='explicit', seed=0, save_every=10)
Phi3 = empirical_kernel(run['phi'][2])
```
