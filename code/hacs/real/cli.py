"""The commands of ``hacs real``: the real FR3 (torque server, cameras and bridge, episodes, the page, checks, training).
Standard library and hacs.config only: ``hacs real --help`` runs in any Python."""
from hacs.config import Command

COMMANDS: dict[str, Command] = {
    # a session on the robot PC
    'setup': Command('host', 'hacs.real.launch:setup', "the robot PC's environments and the torque server's build"),
    'fetch-models': Command('host', 'hacs.real.launch:fetch_models', "the real policies' weights (data/real)"),
    'server': Command('host', 'hacs.real.launch:server', 'the 1 kHz torque server (--real, --mock, --check-connection)'),
    'side': Command('host', 'hacs.real.launch:side', 'the robot side: cameras, the bridge, EdgeTAM (--arm teleop: '
                    'the teleop)'),
    'start': Command('host', 'hacs.real.launch:start', 'a whole session: torque server or teleop, robot side, the page '
                     '(--planner hermes|curobo, --method native|hacs)'),
    'page': Command('real', 'hacs.real.commands.page:main', 'the deployment page (http://localhost:8800)'),
    'eval': Command('real', 'hacs.real.commands.episodes:main', 'episodes from the terminal (the operator judges each; '
                    '--method, --planner)'),
    'curobo-server': Command('real', 'hacs.real.commands.curobo_server:main',
                             'cuRobo built once and kept running (--planner curobo)'),
    # the trials (a campaign on the page: Setup, Campaign)
    'trials-summary': Command('real', 'hacs.real.commands.trials:main',
                              "a trial campaign's tables again, from its episodes' files (results/real/<campaign>/)"),
    # the torque server
    'ping': Command('real', 'hacs.real.commands.server_ops:ping', "the torque server's state"),
    'stop': Command('real', 'hacs.real.commands.server_ops:stop', 'a protective stop of the torque server'),
    'clear-fault': Command('real', 'hacs.real.commands.server_ops:clear_fault', "the torque server's fault acknowledged"),
    # checks without the robot
    'check': Command('real', 'hacs.real.commands.check:main', 'checks: server | arm-model | policies | hermes'),
    # data and training
    'dataset': Command('real', 'hacs.real.commands.dataset:main', "the demonstrations as the diffusion policy's data"),
    'train-dp': Command('train', 'hacs.real.commands.train_dp:main', "the diffusion policy's training (robomimic)"),
    'train-baku': Command('baku', 'hacs.real.commands.train_baku:main', 'BAKU trained on the demonstrations'),
    'lang-cache': Command('real', 'hacs.real.commands.lang_cache:main', "the instructions' CLIP embeddings (cached)"),
    # internal
    '_baku-server': Command('baku', 'hacs.real.commands.baku_server:main', "a BAKU snapshot's process (hacs/real/baku.py)"),
}
