"""Install the dependency groups for the HiRE-3D ScanQA release."""

import argparse
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
GROUPS = {
    'base': (),
    'data': ('data.txt',),
    'run': ('run.txt',),
    'bridgeqa': ('bridgeqa.txt',),
    'all': ('bridgeqa.txt', 'data.txt'),
}


def pip_install(*args):
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', *args],
        cwd=ROOT,
        check=True,
    )


def compiled_dependency_indexes():
    try:
        import torch
    except ImportError as error:
        raise SystemExit(
            'Install the CUDA build of PyTorch first. See docs/installation.md.'
        ) from error
    if not torch.version.cuda:
        raise SystemExit(
            'A CUDA build of PyTorch is required. See docs/installation.md.'
        )
    torch_version = torch.__version__.split('+', 1)[0]
    cuda = torch.version.cuda.replace('.', '')
    torch_series = '.'.join(torch_version.split('.')[:2])
    py_minor = f'{sys.version_info.major}{sys.version_info.minor}'
    return {
        'mmcv': (
            f'https://download.openmmlab.com/mmcv/dist/cu{cuda}/'
            f'torch{torch_series}/index.html'
        ),
        'pytorch3d': (
            'https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/'
            f'py{py_minor}_cu{cuda}_pyt{torch_version.replace(".", "")}/download.html'
        ),
    }


def requirements(filename):
    for text in filename.read_text(encoding='utf-8').splitlines():
        line = text.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('-r '):
            yield from requirements(filename.parent / line.split(maxsplit=1)[1])
        else:
            yield line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=GROUPS, nargs='?', default='bridgeqa')
    args = parser.parse_args()
    indexes = compiled_dependency_indexes() if args.mode in {
        'run', 'bridgeqa', 'all'
    } else {}
    files = ('base.txt', *GROUPS[args.mode])
    deps = dict.fromkeys(
        line
        for filename in files
        for line in requirements(ROOT / 'requirements' / filename)
    )
    for line in deps:
        name = re.split(r'[<>=!~@\s]', line, maxsplit=1)[0].lower()
        if name in indexes:
            pip_install(line, '--find-links', indexes[name])
        else:
            pip_install(line)
    pip_install('--editable', '.')


if __name__ == '__main__':
    main()
