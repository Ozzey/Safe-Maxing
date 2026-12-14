"""How a scene's obstacle moves: static, sweeping back and forth (sweep_offset) or crossing once and leaving the scene
(cross_offset, gone). The scenes themselves are the rows of data/sim/scenes/<tag>.jsonl (hacs/sim/files.py)."""


def sweep_offset(t, amp, speed, acc, phase):
    """A 'sweep' obstacle's offset (m) along its sweep direction at time t (s) (2026-11-25, as PACS's benchmark's
    obstacle: back and forth through the scene's point): constant `speed` between -amp and +amp, turning around at the
    ends with constant deceleration `acc`; `phase` in [0, 1) of the period sets where it starts."""
    d = speed * speed / (2. * acc)                                # the turnaround's distance
    ts, tt = (2. * amp - 2. * d) / speed, 2. * speed / acc        # a straight leg, a turnaround
    period = 2. * (ts + tt)
    u = (t + phase * period) % period
    for sign in (1., -1.):
        if u < ts:
            return sign * (-amp + d + speed * u)
        u -= ts
        if u < tt:
            return sign * (amp - d + speed * u - 0.5 * acc * u * u)
        u -= tt
    return -amp + d


def cross_offset(t, speed, t_cross, beyond=0.6):
    """A 'moving' obstacle's offset (m) along its direction at time t (s) (2026-11-25): it moves at constant `speed` the
    whole time, passes the scene's point at t_cross and stops `beyond` m past it (out of the arm's reach)."""
    return min(speed * (t - t_cross), beyond)


def motion_offset(o, t):
    """The offset along o['dir'] of an obstacle entry o at time t: 0 (static), its sweep or its crossing."""
    if o.get('sweep'):
        w = o['sweep']
        return sweep_offset(t, w['amp'], w['speed'], w['acc'], w['phase'])
    if o.get('cross'):
        c = o['cross']
        return cross_offset(t, c['speed'], c['t_cross'], c.get('beyond', 0.6))
    return 0.


def gone(o, t):
    """A crossing obstacle that has gone on out of the scene (`beyond` m past its point): removed, no longer measured."""
    c = o.get('cross')
    return bool(c) and c['speed'] * (t - c['t_cross']) >= c.get('beyond', 0.6) - 1e-9

