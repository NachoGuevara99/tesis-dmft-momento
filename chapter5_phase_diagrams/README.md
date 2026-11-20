# chapter5_phase_diagrams

Phase diagrams in the plane `(gamma, eta)` and the alignment with the task
(Chapter 5 and Appendix D). Networks in PyTorch, trained on full MNIST with
mini-batch SGD with momentum. Needs a GPU for the sizes of the thesis.

## model.py

The network and the measurements:

- `MLP`: hidden layers `W x / sqrt(fan_in)` and readout `W x / N`, all weights
  `N(0, 1)`, output divided by `gamma` (the same parametrization as
  `common.network`).
- `CenteredModel`: trains on `f(theta) - f(theta(0))`.
- `cka_task`: CKA between the kernel of the last hidden layer and the task kernel
  `Y = y y^T` (one-hot labels).
- `index_stream`: the indices of all mini-batches, concatenated random
  permutations of the training set.

## phase_diagram.py

Trains every point of a grid of `eta` and `gamma` and records the test accuracy,
the test loss and the CKA.

1. Load full MNIST (`common.data.load_mnist`); the probe set for the CKA is the
   first `probe_size` test images.
2. For each `(eta, gamma)`, `train_point` initializes the network with seed
   `seed` (float64 when `gamma < 0.01`), draws the initial momenta `N(0, c)` and
   runs `T_steps` steps of
   `P <- P + dt (-P - eta N grad L)/tau`, `W <- W + dt (P_old + P_new)/2`
   (`midpoint`; also `explicit` and `semi_implicit`, and plain SGD for `tau = 0`),
   with `L` the mean squared error on a batch of `batch_size` images. At
   log-spaced steps it evaluates accuracy, loss and CKA. A point whose loss is
   not finite is marked as diverged.
3. The rows of `eta` are independent, so the grid can be split in `n_chunks`
   jobs with `--chunk`.

Writes `results_<label>.npz` (final accuracy, CKA and loss on the grid, and their
trajectories), `table_<label>.txt` and `parameters_<label>.json`.

```bash
python chapter5_phase_diagrams/phase_diagram.py --N 64 --nonlin tanh --c 0 --tau 1 --dt 0.1 \
    --eta_exp -10 10 41 --gamma_exp -5 5 21 --T_steps 5000 --chunk 0 --n_chunks 3 \
    --out results/diagrams/tau1_c0/N64
```
