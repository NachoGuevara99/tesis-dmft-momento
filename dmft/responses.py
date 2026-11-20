import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

from dmft.fields import operators


def solve_responses(Phi_prev, G_next, A_prev, B_l, R, h, z, phi, dphi, ddphi, t, dt,
                    eta, gamma, tau, c, num_step=40, batch_size=8, tol=1e-8):
    """Response kernels A^l = <d phi(h^l)/d r^l> and B^{l-1} = <d g^l/d u^l> of one layer.

    The Jacobians of the field equations are found by fixed-point iteration, in
    batches of samples; they are discrete, so they already include dt.

    Args:
        Phi_prev, G_next, A_prev, B_l, R, t, dt, eta, gamma, tau, c: as in fields.operators.
        h, z: converged fields of the layer (samples, n_t, n).
        phi, dphi, ddphi: activation and its first two derivatives.
        num_step: maximum number of iterations.
        batch_size: samples processed at once (memory only, not the result).
        tol: relative change at which the iteration stops.
    Returns:
        A_l, B_prev, each (n_t, n, n_t, n).
    """
    n_t, n = Phi_prev.shape[0], Phi_prev.shape[1]
    Op_h, Op_z = operators(Phi_prev, G_next, A_prev, B_l, R, t, dt, eta, gamma, tau, c)
    ident = jnp.einsum('ts,mn->tmsn', jnp.eye(n_t), jnp.eye(n))
    n_samples = h.shape[0]
    n_batches = max(1, -(-n_samples // batch_size))
    A_sum = jnp.zeros((n_t, n, n_t, n))
    B_sum = jnp.zeros((n_t, n, n_t, n))
    covered = 0
    for b in range(n_batches):
        sl = slice(b * batch_size, (b + 1) * batch_size)
        hb, zb = h[sl], z[sl]
        nb = hb.shape[0]
        d1 = dphi(hb)
        d2 = ddphi(hb) * zb
        id_b = jnp.broadcast_to(ident, (nb,) + ident.shape)
        zero = jnp.zeros((nb, n_t, n, n_t, n))
        dh_du, dz_dr = id_b, id_b
        dh_dr, dz_du = zero, zero
        for _ in range(num_step):
            dg_du = (jnp.einsum('btm,btmsn->btmsn', d1, dz_du)
                     + jnp.einsum('btm,btmsn->btmsn', d2, dh_du))
            dg_dr = (jnp.einsum('btm,btmsn->btmsn', d1, dz_dr)
                     + jnp.einsum('btm,btmsn->btmsn', d2, dh_dr))
            dh_du = id_b + jnp.einsum('tmuv,buvsn->btmsn', Op_h, dg_du)
            dh_dr_new = jnp.einsum('tmuv,buvsn->btmsn', Op_h, dg_dr)
            change = jnp.sqrt(jnp.mean((dh_dr_new - dh_dr) ** 2) / (jnp.mean(dh_dr ** 2) + 1e-30))
            dh_dr = dh_dr_new
            dphi_du = jnp.einsum('btm,btmsn->btmsn', d1, dh_du)
            dphi_dr = jnp.einsum('btm,btmsn->btmsn', d1, dh_dr)
            dz_dr = id_b + jnp.einsum('tmuv,buvsn->btmsn', Op_z, dphi_dr)
            dz_du = jnp.einsum('tmuv,buvsn->btmsn', Op_z, dphi_du)
            if change < tol:
                break
        A_sum = A_sum + jnp.mean(dphi_dr, axis=0) * (nb / n_samples)
        B_sum = B_sum + jnp.mean(dg_du, axis=0) * (nb / n_samples)
        covered += nb
    if covered != n_samples:
        raise RuntimeError('batches covered %d of %d samples' % (covered, n_samples))
    return A_sum, B_sum
