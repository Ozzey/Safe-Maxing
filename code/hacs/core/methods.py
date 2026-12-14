"""The registry of every method (METHODS): name -> factory(env, **options).

HACS (our method, key 'hacs') and the policy alone (key 'native') are in hacs/core/method.py; PACS with its SSM shield
(key 'pacs-ssm') in hacs/core/baselines.py.
"""
from functools import partial

from .baselines import PACS
from .method import HACS, PolicyAlone

METHODS = {'hacs': HACS,                       # OUR METHOD (hacs/core/method.py)
           'native': PolicyAlone,              # the policy alone with the benchmark's own controller (hacs/core/method.py)
           'pacs-ssm': partial(PACS, mode='SSM')}
