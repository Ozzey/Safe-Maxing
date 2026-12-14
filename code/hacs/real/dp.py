import importlib.util
import sys
import types

from hacs.core import dp


class _LazyLangUtils(types.ModuleType):
    """robomimic.utils.lang_utils loads CLIP when it is imported (robomimic's file_utils and obs_nets import it, so loading
    any policy loaded CLIP). In its place until an embedding is asked for (2026-12-02): the same names, CLIP loaded on
    the first get_lang_emb. A policy given its instruction's embedding ('lang_emb' in the observation:
    hacs/real/environment.py, from hacs/real/assets/lang_emb_clip_vit_l14.json) never loads it; otherwise the first embedding loads it, as before."""
    LANG_EMB_OBS_KEY = 'lang_emb'

    def _real(self):
        if '_module' not in self.__dict__:
            path = importlib.util.find_spec('robomimic').submodule_search_locations[0] + '/utils/lang_utils.py'
            spec = importlib.util.spec_from_file_location('_robomimic_lang_utils', path)
            self.__dict__['_module'] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.__dict__['_module'])
        return self.__dict__['_module']

    def get_lang_emb(self, lang):
        return self._real().get_lang_emb(lang)

    def get_lang_emb_shape(self):
        return self._real().get_lang_emb_shape()

    def __getattr__(self, name):                            # (anything else robomimic asks for: its own; not the
        if name.startswith('_'):                            # module machinery's __file__ etc., which every import of
            raise AttributeError(name)                      # torch looks up on every module)
        return getattr(self._real(), name)


if 'robomimic.utils.lang_utils' not in sys.modules:
    sys.modules['robomimic.utils.lang_utils'] = _LazyLangUtils('robomimic.utils.lang_utils')


class DiffusionPolicy(dp.DiffusionPolicy):
    REAL_CAMERAS = {'table_cam': 'static', 'wrist_cam': 'wrist'}     # its image inputs <- the real robot's cameras

    def _inputs(self, obs):
        """The real robot's observation has whole camera frames ('frames' by camera name, 'cameras': which is which,
        hacs/real/environment.py): each image input is its camera's frame resized to the input's size (cv2 INTER_AREA,
        as hacs real dataset made the training images)."""
        if 'frames' in obs:
            import cv2
            obs = dict(obs, **{k: cv2.resize(obs['frames'][obs['cameras'][role]], tuple(self.algo.obs_shapes[k][1:][::-1]),
                                             interpolation=cv2.INTER_AREA)
                               for k, role in self.REAL_CAMERAS.items() if k in self.keys and k not in obs})
        return super()._inputs(obs)
