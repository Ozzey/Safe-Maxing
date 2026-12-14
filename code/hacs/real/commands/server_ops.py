"""hacs real ping | stop | clear-fault: the torque server's state, a protective stop, or a fault acknowledged (the
operator's): hacs/real/torque_server.py server_op."""
import argparse

from ..torque_server import server_op


def _op(op, about, argv):
    argparse.ArgumentParser(prog=f'hacs real {op}', description=about).parse_args(argv)
    return server_op(op)


def ping(argv):
    return _op('ping', "the torque server's state (mode, fault, joints, missed deadlines, rejected commands)", argv)


def stop(argv):
    return _op('stop', 'a protective stop of the torque server, then its state', argv)


def clear_fault(argv):
    return _op('clear-fault', "the torque server's fault acknowledged (the operator's), then its state", argv)
