import jax.numpy as jnp
from jax.scipy.special import erf as _erf


def _tanh(beta):
    phi = lambda h: jnp.tanh(beta * h) / beta
    dphi = lambda h: 1.0 - jnp.tanh(beta * h) ** 2
    ddphi = lambda h: -2.0 * beta * jnp.tanh(beta * h) * (1.0 - jnp.tanh(beta * h) ** 2)
    return phi, dphi, ddphi


def _softplus(beta):
    phi = lambda h: jnp.sqrt(2.0) / beta * jnp.logaddexp(0.0, beta * h)
    dphi = lambda h: jnp.sqrt(2.0) / (1.0 + jnp.exp(-beta * h))
    ddphi = lambda h: jnp.sqrt(2.0) * beta * jnp.exp(-beta * h) / (1.0 + jnp.exp(-beta * h)) ** 2
    return phi, dphi, ddphi


def _relu(beta):
    phi = lambda h: jnp.sqrt(2.0) * jnp.maximum(h, 0.0)
    dphi = lambda h: jnp.sqrt(2.0) * (h > 0.0)
    ddphi = lambda h: jnp.zeros_like(h)
    return phi, dphi, ddphi


def _erf_act(beta):
    a = beta / jnp.sqrt(2.0)
    phi = lambda h: _erf(a * h)
    dphi = lambda h: 2.0 * a / jnp.sqrt(jnp.pi) * jnp.exp(-(a * h) ** 2)
    ddphi = lambda h: -4.0 * a ** 3 / jnp.sqrt(jnp.pi) * h * jnp.exp(-(a * h) ** 2)
    return phi, dphi, ddphi


def _linear(beta):
    phi = lambda h: h
    dphi = lambda h: jnp.ones_like(h)
    ddphi = lambda h: jnp.zeros_like(h)
    return phi, dphi, ddphi


ACTIVATIONS = {'tanh': _tanh, 'softplus': _softplus, 'relu': _relu, 'erf': _erf_act,
               'linear': _linear}


def get_activation(name, beta=1.0):
    """Activation function and its first two derivatives.

    Args:
        name: 'tanh' tanh(beta h)/beta, 'softplus' sqrt(2)/beta log(1 + exp(beta h)),
            'relu' sqrt(2) max(h, 0), 'erf' erf(beta h/sqrt(2)) or 'linear' h.
        beta: shape parameter; ignored for 'relu' and 'linear'.
    Returns:
        (phi, dphi, ddphi), element-wise callables.
    """
    if name not in ACTIVATIONS:
        raise ValueError('unknown activation %r, expected one of %s' % (name, sorted(ACTIVATIONS)))
    return ACTIVATIONS[name](beta)
