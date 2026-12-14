from hacs import config
from hacs.core import policies

DATA = config.DATA / 'real'


def _dp(checkpoint, **options):
    from .dp import DiffusionPolicy
    return DiffusionPolicy(checkpoint, **options)


def _baku(checkpoint, **options):
    from .baku import BakuPolicy
    return BakuPolicy(checkpoint, device=options.get('device'), seed=options.get('seed', 0))


KINDS = {'dp': _dp, 'baku': _baku}


def resolve(which):
    return policies.resolve(which, DATA, KINDS)


def load_policy(which, **options):
    return policies.load_policy(which, DATA, KINDS, **options)
