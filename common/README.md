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
