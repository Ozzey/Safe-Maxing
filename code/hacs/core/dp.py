"""Diffusion policy: the implementation PACS uses (robomimic 0.5 as forked for PACS, HACS_ROBOMIMIC_DIR,
`robomimic/algo/diffusion_policy.py`; network and training settings from their config), with our inputs: the groups of
Environment.observation() (hacs/core/interface.py ACTION_SPACES 'inputs', plus 'obstacle' for a policy told the obstacle), written with the
datasets (hacs sim dataset) and given by the method at test time (SafetyMethod.observe).
`DiffusionPolicy` runs a trained checkpoint for several environments at once: their observation histories and one batched
sampling of whole action plans; what a safety method does with a plan (how many it asks for, how many actions it
executes, when it drops one) is the method's own rule (hacs/core/interface.py SafetyMethod).
hacs/core/policies.py load_policy runs a checkpoint by name, kind or path.
"""
from collections import deque

import numpy as np


class DiffusionPolicy:
    """A trained robomimic diffusion policy for environments 0..n-1 at once. Observations: dicts of input groups (the policy
    uses the groups it was trained on).
    reset(i, obs, seed) starts environment i's observation history with copies of obs (robomimic's frame stacking) and its
    own noise generator (seeded by the episode's seed: an episode's samples do not depend on which other episodes are
    sampled with it, up to last-digit differences of batched GPU arithmetic), observe(i, obs) appends, sample(requests) draws whole plans for several environments in one batched
    sampling.
    steps: denoising steps with a DDIM sampler on the same trained network (10 by default: the usual way to run a 100-step-
    trained diffusion policy in real time); steps=None: the checkpoint's own sampler and steps (PACS: 100 DDPM steps)."""

    def __init__(self, checkpoint, device=None, seed=0, steps=10):
        import torch
        import robomimic.utils.file_utils as FileUtils
        self.torch = torch
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ckpt = FileUtils.maybe_dict_from_checkpoint(ckpt_path=str(checkpoint))
        if isinstance(ckpt['shape_metadata'], list):              # trained on several datasets (one per task): same shapes
            ckpt['shape_metadata'] = ckpt['shape_metadata'][0]
        self.policy, self.ckpt = FileUtils.policy_from_checkpoint(ckpt_dict=ckpt, device=self.device, verbose=False)
        import robomimic.utils.obs_utils as ObsUtils
        # robomimic keeps the input modalities in module globals, which other robomimic users in the same process can
        # reset: this policy's are kept and put back before each sampling (_modalities)
        self.ObsUtils = ObsUtils
        self.modalities = (ObsUtils.OBS_KEYS_TO_MODALITIES.copy(), {k: list(v) for k, v in ObsUtils.OBS_MODALITIES_TO_KEYS.items()})
        self.policy.start_episode()
        self.algo = self.policy.policy
        self.keys = list(self.algo.obs_shapes)                     # the input groups this policy was trained on
        horizon = self.algo.algo_config.horizon
        self.To, self.Ta, self.Tp = int(horizon.observation_horizon), int(horizon.action_horizon), int(horizon.prediction_horizon)
        self.sampler, self.steps = None, None
        if steps:
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler
            cfg = self.algo.algo_config.ddpm
            self.sampler = DDIMScheduler(num_train_timesteps=cfg.num_train_timesteps, beta_schedule=cfg.beta_schedule,
                                         clip_sample=cfg.clip_sample, prediction_type=cfg.prediction_type)
            self.steps = int(steps)
        self.state, self.lang = {}, {}
        torch.manual_seed(seed)
        # HACS_SEPARATE_SAMPLING=1 (2026-11-19): every environment's request sampled on its own, with cuDNN's deterministic
        # algorithms, so that an episode's plans do not depend on how many environments run or which ones ask together
        # (one batched sampling changes the last digits with the batch, and an episode diverges from there); slower
        import os
        self.separate = os.environ.get('HACS_SEPARATE_SAMPLING') == '1'
        if self.separate:
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True

    def _inputs(self, obs):
        """A language-conditioned policy's 'lang_emb': the CLIP embedding of the observation's 'instruction' (as robomimic
        embeds each training dataset's instruction)."""
        if 'lang_emb' not in self.keys or 'lang_emb' in obs:
            return obs
        text = obs['instruction']
        if text not in self.lang:
            import robomimic.utils.lang_utils as LangUtils
            self.lang[text] = LangUtils.get_lang_emb(text).cpu().numpy()
        return dict(obs, lang_emb=self.lang[text])

    def reset(self, i, obs, seed=None):
        generator = None
        if seed is not None:
            generator = self.torch.Generator(device=self.device)
            generator.manual_seed(int(seed))
        self.state[i] = dict(history=deque([self._inputs(obs)] * self.To, maxlen=self.To), generator=generator)

    def observe(self, i, obs):
        self.state[i]['history'].append(self._inputs(obs))

    def sample(self, requests):
        """requests: [(environment, number of sequences)] -> {environment: plans (n, Tp - To + 1, action)}: the predicted
        actions from now on (robomimic executes the first action_horizon of them), clipped to [-1, 1]. One batched
        sampling, environments in the order given, each one's history repeated n times."""
        requests = [(i, int(n)) for i, n in requests if n > 0]
        if not requests:
            return {}
        if self.separate and len(requests) > 1:
            out = {}
            for r in requests:
                out.update(self.sample([r]))
            return out
        torch = self.torch
        ob = {k: np.concatenate([np.repeat(np.stack([h[k] for h in self.state[i]['history']])[None], n, axis=0) for i, n in requests])
              for k in self.keys}                                                                   # (sum n, To, d)
        self._modalities()
        with torch.no_grad():
            ob = self.policy._prepare_observation(ob, batched_ob=True)
            noise = torch.cat([torch.randn((n, self.Tp, self.algo.ac_dim), generator=self.state[i]['generator'], device=self.device)
                               for i, n in requests])                                              # each episode's own draws
            actions = self._sample(ob, noise).clamp(-1., 1.).cpu().numpy()                          # (sum n, H, 7)
        out, at = {}, 0
        for i, n in requests:
            out[i], at = actions[at:at + n], at + n
        return out

    def _modalities(self):
        """Puts this policy's input modalities back into robomimic's globals if something changed them."""
        U, (keys, groups) = self.ObsUtils, self.modalities
        if U.OBS_KEYS_TO_MODALITIES is None or any(dict.get(U.OBS_KEYS_TO_MODALITIES, k) != v for k, v in keys.items()):
            U.OBS_KEYS_TO_MODALITIES = U.ObservationKeyToModalityDict(keys)
            U.OBS_MODALITIES_TO_KEYS = {k: list(v) for k, v in groups.items()}

    def _sample(self, ob, action):
        """The sampling loop of robomimic's `_get_action_trajectory` from the initial noise `action`, returning every
        predicted action from the current one on (theirs returns only the executed ones), with the DDIM sampler and
        `self.steps` steps (deterministic after the initial noise) or the checkpoint's own (DDPM draws more noise from
        torch's global generator)."""
        import robomimic.utils.tensor_utils as TensorUtils
        nets = self.algo.nets
        features = TensorUtils.time_distributed({'obs': ob, 'goal': None}, nets['policy']['obs_encoder'], inputs_as_kwargs=True)
        cond = features.flatten(start_dim=1)
        if self.sampler is None:                       # the checkpoint's own (robomimic: ddpm if enabled, else ddim)
            cfg = self.algo.algo_config
            sampler = self.algo.noise_scheduler
            steps = cfg.ddpm.num_inference_timesteps if cfg.ddpm.enabled else cfg.ddim.num_inference_timesteps
        else:
            sampler, steps = self.sampler, self.steps
        sampler.set_timesteps(steps)
        for k in sampler.timesteps:
            noise = nets['policy']['noise_pred_net'](sample=action, timestep=k, global_cond=cond)
            action = sampler.step(model_output=noise, timestep=k, sample=action).prev_sample
        return action[:, self.To - 1:]
