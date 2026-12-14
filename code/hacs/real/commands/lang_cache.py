"""The CLIP embeddings of the real tasks' instructions (hacs/core/spec.py REAL_TASKS: the name with spaces), cached in
hacs/real/assets/lang_emb_clip_vit_l14.json, so that a deployment never loads CLIP (hacs/real/environment.py puts them
into the observation as 'lang_emb'; hacs/real/dp.py then uses them as given). Computed with robomimic's own encoder
(HACS_ROBOMIMIC_DIR robomimic/utils/lang_utils.py: openai/clip-vit-large-patch14, text_embeds, 768 numbers), the one
the policies were trained with (each training dataset's 'lang').

usage: hacs real lang-cache [--check]      (--check: compares the cache with a fresh computation)
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / 'assets' / 'lang_emb_clip_vit_l14.json'


def real_lang_utils():
    """robomimic's lang_utils itself (hacs/real/dp.py may have put a lazy stand-in in its place)."""
    import robomimic
    path = Path(robomimic.__file__).parent / 'utils' / 'lang_utils.py'
    spec = importlib.util.spec_from_file_location('_robomimic_lang_utils', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv):
    from hacs.core.spec import REAL_TASKS
    p = argparse.ArgumentParser(prog='hacs real lang-cache', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true')
    args = p.parse_args(argv)
    lang = real_lang_utils()
    texts = [t.replace('_', ' ') for t in REAL_TASKS]
    emb = {t: lang.get_lang_emb(t).cpu().numpy().astype(np.float32) for t in texts}
    if args.check:
        cache = json.loads(CACHE.read_text())
        for t in texts:
            print('%-60s max difference %.2e' % (t, float(np.abs(np.asarray(cache['embeddings'][t], np.float32) - emb[t]).max())))
        return
    CACHE.write_text(json.dumps(dict(model=lang.tokenizer, source='robomimic.utils.lang_utils.get_lang_emb (text_embeds)',
                                     embeddings={t: v.tolist() for t, v in emb.items()}), indent=0))
    print('wrote', CACHE, len(emb), 'instructions')
