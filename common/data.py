import os
import pickle

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MNIST_DIR = os.path.join(REPO, 'data', 'mnist')
CIFAR_DIR = os.path.join(REPO, 'data', 'cifar10')
MNIST_FILES = {
    'train_x': 'train-images-idx3-ubyte',
    'train_y': 'train-labels-idx1-ubyte',
    'test_x': 't10k-images-idx3-ubyte',
    'test_y': 't10k-labels-idx1-ubyte',
}
CIFAR_BATCH = 'data_batch_1'
LUMA = (0.2989, 0.5870, 0.1140)
PROBLEM_FILE = 'problem.npz'


def read_idx(path):
    """Read an IDX file.

    Args:
        path: path to the file.
    Returns:
        uint8 array with the shape stored in the header.
    """
    with open(path, 'rb') as f:
        n_dims = int.from_bytes(f.read(4), 'big') & 0xFF
        dims = [int.from_bytes(f.read(4), 'big') for _ in range(n_dims)]
        buf = f.read()
    return np.frombuffer(buf, dtype=np.uint8).reshape(dims)


def _mnist_path(folder, key):
    path = os.path.join(folder or MNIST_DIR, MNIST_FILES[key])
    if not os.path.exists(path):
        raise FileNotFoundError('MNIST file not found: %s (see README.md, Datasets)' % path)
    return path


def load_mnist(folder=None, with_test=True, center=True, normalize=True):
    """Full MNIST, used for the phase diagrams.

    Args:
        folder: folder with the IDX files (default data/mnist).
        with_test: also load the test set.
        center: subtract the mean training image from both sets.
        normalize: apply (x/255 - 0.1307)/0.3081.
    Returns:
        X_train (60000, 784), y_train (60000,), X_test (10000, 784), y_test (10000,);
        the last two are None if with_test is False.
    """
    X_tr = read_idx(_mnist_path(folder, 'train_x')).reshape(-1, 784).astype(np.float64)
    y_tr = read_idx(_mnist_path(folder, 'train_y')).astype(np.int64)
    X_te = y_te = None
    if with_test:
        X_te = read_idx(_mnist_path(folder, 'test_x')).reshape(-1, 784).astype(np.float64)
        y_te = read_idx(_mnist_path(folder, 'test_y')).astype(np.int64)
    if normalize:
        X_tr = (X_tr / 255.0 - 0.1307) / 0.3081
        if X_te is not None:
            X_te = (X_te / 255.0 - 0.1307) / 0.3081
    if center:
        mean = X_tr.mean(axis=0, keepdims=True)
        X_tr = X_tr - mean
        if X_te is not None:
            X_te = X_te - mean
    return X_tr, y_tr, X_te, y_te


def load_cifar10_gray(folder=None):
    """CIFAR-10 training batch in grayscale.

    Args:
        folder: folder with data_batch_1 (default data/cifar10).
    Returns:
        images (10000, 32, 32) in [0, 1], labels (10000,).
    """
    path = os.path.join(folder or CIFAR_DIR, CIFAR_BATCH)
    if not os.path.exists(path):
        raise FileNotFoundError('CIFAR-10 file not found: %s (see README.md, Datasets)' % path)
    with open(path, 'rb') as f:
        d = pickle.load(f, encoding='bytes')
    raw, labels = d[b'data'], np.array(d[b'labels'])
    rgb = raw.reshape(raw.shape[0], 3, 32, 32).transpose(0, 2, 3, 1) / 255.0
    gray = LUMA[0] * rgb[:, :, :, 0] + LUMA[1] * rgb[:, :, :, 1] + LUMA[2] * rgb[:, :, :, 2]
    return gray, labels


def _two_classes(images, labels, n, class_a, class_b, rng):
    if n % 2 != 0:
        raise ValueError('n must be even, got %d' % n)
    sel = []
    for cls in (class_a, class_b):
        idx = np.flatnonzero(labels == cls)
        sel.append(idx[:n // 2] if rng is None else rng.choice(idx, size=n // 2, replace=False))
    return images[np.concatenate(sel)].reshape(n, -1).astype(np.float64)


def _finish(X, n, center):
    if center:
        X = X - X.mean(axis=0, keepdims=True)
    X = X / np.sqrt(np.mean(X ** 2))
    y = np.concatenate([-np.ones(n // 2), np.ones(n // 2)])
    return X.T, y


def mnist_problem(n=10, class_a=0, class_b=1, seed=0, folder=None, center=True):
    """Binary MNIST problem with n images, n/2 of each class.

    Args:
        n: number of images (even).
        class_a, class_b: digits with labels -1 and +1.
        seed: seed of the random choice of images within each class.
        folder: folder with the IDX files.
        center: subtract the mean of the n images.
    Returns:
        X (784, n) with <X^2> = 1, y (n,) with -1 for class_a and +1 for class_b.
    """
    images = read_idx(_mnist_path(folder, 'train_x')) / 255.0
    labels = read_idx(_mnist_path(folder, 'train_y'))
    X = _two_classes(images, labels, n, class_a, class_b, np.random.default_rng(seed))
    return _finish(X, n, center)


def cifar10_problem(n=10, class_a=0, class_b=1, seed=0, folder=None, first=True, center=False):
    """Binary CIFAR-10 problem with n grayscale images, n/2 of each class.

    Args:
        n: number of images (even).
        class_a, class_b: classes with labels -1 and +1 (0 airplane, 1 automobile).
        seed: seed of the random choice, used only if first is False.
        folder: folder with data_batch_1.
        first: take the first n/2 images of each class, as Bordelon and Pehlevan.
        center: subtract the mean of the n images.
    Returns:
        X (1024, n) with <X^2> = 1, y (n,) with -1 for class_a and +1 for class_b.
    """
    images, labels = load_cifar10_gray(folder)
    rng = None if first else np.random.default_rng(seed)
    X = _two_classes(images, labels, n, class_a, class_b, rng)
    return _finish(X, n, center)


def data_kernel(X):
    """Data kernel K^x = X^T X / D.

    Args:
        X: inputs (D, n).
    Returns:
        K^x (n, n).
    """
    return X.T @ X / X.shape[0]


def build_problem(dataset, n=10, seed=0, **kwargs):
    """Inputs, labels and data kernel of a binary problem.

    Args:
        dataset: 'mnist' or 'cifar10'.
        n: number of images.
        seed: data seed; for CIFAR-10, seed 0 takes the first images and any
            other seed a random choice.
        kwargs: passed to mnist_problem or cifar10_problem.
    Returns:
        X (D, n), y (n,), K^x (n, n).
    """
    if dataset == 'mnist':
        X, y = mnist_problem(n=n, seed=seed, **kwargs)
    elif dataset == 'cifar10':
        kwargs.setdefault('first', seed == 0)
        X, y = cifar10_problem(n=n, seed=seed, **kwargs)
    else:
        raise ValueError('unknown dataset: %r' % dataset)
    return X, y, data_kernel(X)


def save_problem(folder, X, y, Kx, meta=None):
    """Save a problem so that the network and the DMFT solver use the same data.

    Args:
        folder: output folder.
        X, y, Kx: inputs, labels and data kernel.
        meta: optional dict describing the problem.
    """
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, PROBLEM_FILE), X=np.asarray(X), y=np.asarray(y),
                        Kx=np.asarray(Kx), meta=np.array(repr(meta or {})))


def load_problem(folder):
    """Load a problem saved with save_problem.

    Args:
        folder: folder with problem.npz.
    Returns:
        X (D, n), y (n,), K^x (n, n).
    """
    d = np.load(os.path.join(folder, PROBLEM_FILE), allow_pickle=False)
    return d['X'], d['y'], d['Kx']
