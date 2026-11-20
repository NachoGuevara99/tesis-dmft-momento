import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import jax.numpy as jnp
from jax import random

from common.data import build_problem
from common.activations import get_activation
from common.network import init_network, fields

SYMMETRY_TOL = 1e-10


def initial_kernels(Kx, phi_h, N, L):
    """Phi^j(0, 0) for j = 0..L-1 of one network.

    Args:
        Kx: data kernel (n, n).
        phi_h: phi(h^j) of the hidden layers, each (N, n).
        N: width.
        L: number of hidden layers.
    Returns:
        list [Phi^0 = Kx, Phi^1, ..., Phi^{L-1}].
    """
    Phi = [jnp.asarray(Kx)]
    for j in range(1, L):
        f = phi_h[j - 1]
        Phi.append(f.T @ f / N)
    return Phi


def jacobians(params, h, dphi, L):
    """Layer Jacobians J^j_mu = W^j diag(phi'(h^j_mu)) / sqrt(N), j = 1..L-1.

    Args:
        params: weights from common.network.init_network.
        h: pre-activations of the hidden layers, each (N, n).
        dphi: derivative of the activation.
        L: number of hidden layers.
    Returns:
        dict {j: (n, N, N)}.
    """
    N = params[0].shape[0]
    J = {}
    for j in range(1, L):
        dp = dphi(h[j - 1]).T
        J[j] = params[j][None, :, :] * dp[:, None, :] / jnp.sqrt(N)
    return J


def propagator(J, l, k, n, N):
    """Jacobian between layers J^{l<-k}_mu = J^{l-1}_mu ... J^k_mu (identity if k = l).

    Args:
        J: layer Jacobians from jacobians.
        l, k: layers, k <= l.
        n: number of data.
        N: width.
    Returns:
        (n, N, N).
    """
    if k == l:
        return jnp.broadcast_to(jnp.eye(N), (n, N, N))
    M = J[k]
    for j in range(k + 1, l):
        M = J[j] @ M
    return M


def psi_one_network(params, X, Kx, phi, dphi, ddphi, L):
    """The five terms of Psi^L for one realization of the initial weights.

    Args:
        params: weights from common.network.init_network.
        X: inputs (D, n).
        Kx: data kernel (n, n).
        phi, dphi, ddphi: activation and its first two derivatives.
        L: number of hidden layers.
    Returns:
        terms (5, n, n); their sum averaged over networks is Psi^L.
    """
    n = X.shape[1]
    N = params[0].shape[0]
    h, phi_h, _, _ = fields(params, X, phi, dphi)
    Phi = initial_kernels(Kx, phi_h, N, L)
    J = jacobians(params, h, dphi, L)
    hL = h[L - 1]
    fL, dfL, ddfL = phi(hL), dphi(hL), ddphi(hL)
    t1 = t2 = t3 = t4 = t5 = jnp.zeros((n, n))
    for k in range(1, L + 1):
        Jlk = propagator(J, L, k, n, N)
        PhiK = Phi[k - 1]
        dPhiK = jnp.diag(PhiK)
        rn = jnp.sum(Jlk ** 2, axis=2)
        t1 = t1 + 0.5 * (fL.T @ (ddfL * rn.T)) * dPhiK[None, :] / N
        t2 = t2 + 0.5 * ((ddfL * rn.T).T @ fL) * dPhiK[:, None] / N
        s = jnp.einsum('pim,qim->pqi', Jlk, Jlk)
        t3 = t3 + PhiK * jnp.einsum('ia,ib,abi->ab', dfL, dfL, s) / N
        for kp in range(1, k):
            rn_in = jnp.sum(propagator(J, k - 1, kp, n, N) ** 2, axis=2)
            v = (ddphi(h[k - 2]).T * rn_in) @ params[k - 1].T
            w = jnp.einsum('pim,pm->pi', Jlk, v)
            dPhiKp = jnp.diag(Phi[kp - 1])
            pref = 0.5 / N ** 1.5
            t4 = t4 + pref * (fL.T @ (dfL * w.T)) * dPhiKp[None, :]
            t5 = t5 + pref * ((dfL * w.T).T @ fL) * dPhiKp[:, None]
    return np.asarray(jnp.stack([t1, t2, t3, t4, t5]))


def get_args():
    p = argparse.ArgumentParser(description='Theoretical Psi^L, network by network.')
    p.add_argument('--dataset', type=str, required=True, choices=['mnist', 'cifar10'])
    p.add_argument('--n', type=int, default=10, help='number of data')
    p.add_argument('--data_seed', type=int, default=0)
    p.add_argument('--data_dir', type=str, default=None, help='folder with the dataset files')
    p.add_argument('--N', type=int, required=True, help='width')
    p.add_argument('--depth', type=int, default=3, help='number of hidden layers L')
    p.add_argument('--nonlin', type=str, default='tanh')
    p.add_argument('--beta', type=float, default=0.8)
    p.add_argument('--seeds', type=int, default=256, help='number of networks')
    p.add_argument('--seed0', type=int, default=0, help='first network seed')
    p.add_argument('--out', type=str, default='results/psi')
    return p.parse_args()


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    X, y, Kx = build_problem(args.dataset, n=args.n, seed=args.data_seed, folder=args.data_dir)
    phi, dphi, ddphi = get_activation(args.nonlin, args.beta)
    seeds = list(range(args.seed0, args.seed0 + args.seeds))
    terms = np.zeros((len(seeds), 5, args.n, args.n))
    for i, s in enumerate(seeds):
        params, _ = init_network(args.depth, args.N, X.shape[0], 1.0, random.PRNGKey(s))
        terms[i] = psi_one_network(params, X, Kx, phi, dphi, ddphi, args.depth)
        t1, t2, t3, t4, t5 = terms[i]
        if (np.linalg.norm(t2 - t1.T) > SYMMETRY_TOL * max(np.linalg.norm(t1), 1e-300)
                or np.linalg.norm(t5 - t4.T) > SYMMETRY_TOL * max(np.linalg.norm(t4), 1e-300)):
            raise AssertionError('seed %d: terms 2 and 5 are not the transposes of 1 and 4' % s)
    psi = terms.sum(axis=1)
    np.savez_compressed(os.path.join(args.out, 'results.npz'), seeds=np.array(seeds), terms=terms,
                        psi=psi, eigenvalues=np.linalg.eigvalsh(psi.mean(axis=0))[::-1],
                        X=np.asarray(X), y=np.asarray(y), Kx=np.asarray(Kx))
    with open(os.path.join(args.out, 'parameters.json'), 'w') as f:
        json.dump(vars(args), f, indent=1)


if __name__ == '__main__':
    main()
