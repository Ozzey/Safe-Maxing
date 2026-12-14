"""Obstacle tracking from noisy position measurements, per obstacle: IMMTracker.

What every method is given about an obstacle (hacs/core/spec.py): its position, measured at spec.obstacle_sensor_hz with
noise of standard deviation spec.obstacle_obs_noise (clipped at the declared error bound), and the declared bounds.
No velocity is measured: where a method needs one, it is the filter's estimate from the positions.
Constant-velocity model per axis: state (position, velocity); white-noise acceleration of standard deviation
spec.obstacle_acc_max (the declared acceleration bound); measurement noise spec.obstacle_obs_noise. The first
measurement starts the filter at rest with a velocity uncertainty of the declared speed bound.
"""
import numpy as np


class IMMTracker:
    """Interacting multiple models (Blom and Bar-Shalom), per obstacle: 'at rest' (velocity 0, position held with a small
    random walk) and 'constant velocity', each a Kalman filter on (position, velocity) per axis; the models
    switch with probability `switch` per measurement. The estimate is the probability-weighted mixture. Standard for
    targets that stop and go: a still obstacle's velocity estimate stays near zero."""

    def __init__(self, noise_std, acc_std, speed_max, rest_std=0.001, switch=0.02):
        self.r, self.q, self.v0 = float(noise_std) ** 2, float(acc_std) ** 2, float(speed_max)
        self.q_rest, self.p_switch = float(rest_std) ** 2, float(switch)
        self.state = {}

    def reset(self):
        self.state = {}

    def _models(self, dt):
        f_rest, g_rest = np.array([[1., 0.], [0., 0.]]), np.array([[self.q_rest * dt, 0.], [0., 0.]])
        f_cv = np.array([[1., dt], [0., 1.]])
        g_cv = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * self.q
        return [(f_rest, g_rest), (f_cv, g_cv)]

    def update(self, key, t, z):
        """Fold in measurement z (3,) of obstacle `key` at time t; returns (position (3,), velocity (3,))."""
        z = np.asarray(z, float)
        if key not in self.state:
            p0 = np.array([[self.r, 0.], [0., self.v0 ** 2]])
            self.state[key] = [t, [np.stack([z, np.zeros(3)])] * 2, [p0.copy(), p0.copy()], np.array([0.5, 0.5])]
            return z.copy(), np.zeros(3)
        s = self.state[key]
        dt = max(t - s[0], 1e-6)
        xs, ps, mu = s[1], s[2], s[3]
        pi = np.array([[1. - self.p_switch, self.p_switch], [self.p_switch, 1. - self.p_switch]])
        c = pi.T @ mu                                                   # mixing
        w = (pi * mu[:, None]) / np.maximum(c[None, :], 1e-300)         # w[i, j]: from model i into model j
        x0 = [sum(w[i, j] * xs[i] for i in range(2)) for j in range(2)]
        new_x, new_p, like = [], [], np.zeros(2)
        for j, (f, g) in enumerate(self._models(dt)):
            x = x0[j]
            # mixed covariance (one 2x2 for all axes: the spread of the models' estimates averaged over the axes)
            p = sum(w[i, j] * (ps[i] + np.mean([np.outer(xs[i][:, a] - x[:, a], xs[i][:, a] - x[:, a]) for a in range(3)], axis=0))
                    for i in range(2))
            x, p = f @ x, f @ p @ f.T + g
            sv = p[0, 0] + self.r
            k = p[:, 0] / sv
            innov = z - x[0]
            like[j] = np.exp(-0.5 * float(innov @ innov) / sv) / (2 * np.pi * sv) ** 1.5
            new_x.append(x + np.outer(k, innov))
            new_p.append(p - np.outer(k, p[0]))
        mu = c * like
        mu = mu / mu.sum() if mu.sum() > 0 else np.array([0.5, 0.5])
        s[0], s[1], s[2], s[3] = t, new_x, new_p, mu
        x = mu[0] * new_x[0] + mu[1] * new_x[1]
        return x[0].copy(), x[1].copy()
