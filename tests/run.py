"""python plugins/<this plugin>/tests/run.py [test_sound …]: every test file in its own process, whatever the plugin's folder is called.

Another script of this folder can be started the same way: run.py run_full_cycle.py <its arguments>."""
import os
import runpy
import subprocess
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
ROOT = PLUGIN.parents[1]


def module(name, args):
    os.chdir(ROOT)
    sys.path[:] = [str(ROOT), *(p for p in sys.path if Path(p or '.').resolve() != PLUGIN/'tests')]
    sys.argv = [name, *args]
    runpy.run_module(f'{PLUGIN.parent.name}.{PLUGIN.name}.tests.{Path(name).stem}', run_name='__main__', alter_sys=True)


def main(names):
    if names and names[0].endswith('.py'):
        return module(names[0], names[1:])
    names = names or sorted(path.stem for path in (PLUGIN/'tests').glob('test_*.py'))
    failed = []
    for name in names:
        print(f'=== {name}', flush=True)
        if subprocess.run([sys.executable, str(Path(__file__).resolve()), name+'.py']).returncode:
            failed.append(name)
    print('Failed: '+', '.join(failed) if failed else f'All passed: {len(names)} files', flush=True)
    sys.exit(bool(failed))


if __name__ == '__main__':
    main(sys.argv[1:])
