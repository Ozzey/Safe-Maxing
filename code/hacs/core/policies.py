"""The policies, chosen by name as the environments are chosen by task (2026-11-27): everything else (environment,
safety method, evaluation) is the same for every policy.

A policy is anything with this interface (hacs/core/dp.py DiffusionPolicy is the reference):
  reset(i, obs, seed)   environment i's episode starts with observation obs (Environment.observation(): the camera images,
                        'robot_obs', 'instruction', ...); seed: the episode's, for its own noise
  observe(i, obs)       a later observation of environment i (every 100 ms)
  sample(requests)      requests [(i, n)] -> {i: plans (n, H, 7)}: n plans of the next H actions (one per 100 ms, the
                        benchmark's own actions in [-1, 1]) for each environment asked, in one batched call
  keys, Ta, steps       the observation groups it reads; the actions it would execute per plan when run alone; its
                        sampling steps (recorded with the results)
What a safety method does with a plan (how many actions it executes, when it asks again) is the method's rule; every
method here executes 2 actions (0.2 s) and asks again.

load_policy(which, data) takes
  a name of <data>/policies/POLICIES.json     {"<name>": {"kind": "dp", "checkpoint": "<path>", ...}} (a relative path:
                                              relative to <data>)
  "<kind>:<path>"                             a checkpoint of that kind
  a path                                      a robomimic diffusion policy checkpoint file
Kinds: 'dp' the robomimic diffusion policy (hacs/core/dp.py)."""
import json
from pathlib import Path


def _dp(checkpoint, **options):
    from .dp import DiffusionPolicy
    return DiffusionPolicy(checkpoint, **options)


KINDS = {'dp': _dp}


def registry(data):
    if data is None:
        return {}
    path = Path(data) / 'policies' / 'POLICIES.json'
    return json.loads(path.read_text()) if path.exists() else {}


def resolve(which, data=None, kinds=None):
    """(kind, checkpoint path, options) of a registry name, 'kind:path' or a path."""
    which, kinds = str(which), KINDS if kinds is None else kinds
    named = registry(data).get(which)
    if named is not None:
        options = {k: v for k, v in named.items() if k not in ('kind', 'checkpoint', 'note', 'sha256', 'bytes')}
        path = Path(named['checkpoint'])
        return named['kind'], str(path if path.is_absolute() else Path(data) / path), options
    kind, _, path = which.partition(':')
    if kind in kinds and path:
        return kind, path, {}
    return 'dp', which, {}


def load_policy(which, data=None, kinds=None, **options):
    kinds = KINDS if kinds is None else kinds
    kind, checkpoint, named = resolve(which, data, kinds)
    return kinds[kind](checkpoint, **{**named, **options})
