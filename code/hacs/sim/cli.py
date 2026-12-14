"""The commands of ``hacs sim``: name -> (interpreter kind, 'module:function', help). Names starting with '_' are internal
(started by other commands)."""
from hacs.config import Command

C = 'hacs.sim.commands.'
COMMANDS: dict[str, Command] = {
    'eval': Command('sim', C + 'eval:main', '--method native|hacs|pacs [--planner curobo|hermes] with a policy on scene sets '
                    "(one episode per scene; the variant's other reported settings: reproduce)"),
    'reproduce': Command('host', C + 'reproduce:main', "a benchmark's evaluations with the reported settings (--method ..., --planner curobo|hermes)"),
    'smoke': Command('host', C + 'smoke:main', 'a quick check that everything runs (about 15 minutes)'),
    'scenes': Command('sim', C + 'scenes:main', 'scene sets: calvin-static | isaac-static | moving'),
    'record-demos': Command('host', C + 'record_demos:main', "scripted demonstrations of the Isaac Lab tasks"),
    'isaac-search': Command('sim', C + 'isaac_search:main', "the Isaac Lab tasks' obstacle scenes: search and verification"),
    'isaac-place': Command('sim', C + 'isaac_place:main', 'placement search on the Isaac Lab scripted paths'),
    'isaac-choose': Command('sim', C + 'isaac_choose:main', "each Isaac Lab task's 50 scenes from the verified ones, in a picture"),
    'dataset': Command('sim', C + 'dataset:main', "a policy's training data: calvin | isaac"),
    'train-dp': Command('train', C + 'train_dp:main', "a benchmark's diffusion policy: calvin | isaac (robomimic)"),
    'fetch-models': Command('host', C + 'fetch_models:main', 'the evaluated checkpoints from HACS_MODELS_REPO'),
    'build-shield': Command('host', C + 'build_shield:main', "PACS's shield library, patched, into the simulation's Python"),
    'check': Command('sim', C + 'check:main', 'checks: env | isaac | isaac-start | hermes | shield-model | closedloop'),
    'replay-plans': Command('sim', C + 'replay_plans:main', 'recorded detour requests through a planner, offline'),
    '_isaac': Command('isaac', 'hacs.sim.isaac_tasks:main', 'the Isaac Lab simulator process (serve, record, verify)'),
    '_mp-server': Command('sim', C + 'mp_server:main', "the motion planner of the Isaac Lab scripted expert"),
    '_demos-to-paths': Command('sim', C + 'demos_to_paths:main', 'Isaac Lab demonstrations as path files'),
}
