"""Starts a worker as a module of the plugin, whatever the plugin's folder is called: worker_main.py <worker.py> <project> …

The portable Python ignores PYTHONPATH and the current folder, so WanGP's folder is put on the path here and not by «python -m»."""
import os
import runpy
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    os.chdir(PLUGIN.parents[1])
    sys.path[:] = [str(PLUGIN.parents[1]), *(p for p in sys.path if Path(p or '.').resolve() != PLUGIN/'studio')]  # its names could hide others
    sys.argv = sys.argv[1:]
    runpy.run_module(f'{PLUGIN.parent.name}.{PLUGIN.name}.studio.{Path(sys.argv[0]).stem}', run_name='__main__', alter_sys=True)
