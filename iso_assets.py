"""Pinned NVIDIA build inputs, downloaded as data; no driver is installed."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import urllib.request

PINS = json.loads(Path(__file__).with_name('iso-assets.json').read_text(encoding='utf-8'))


def digest(file):
    sha = hashlib.sha256()
    with Path(file).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            sha.update(block)
    return sha.hexdigest()


def download(url, dest, sha256):
    dest = Path(dest)
    if dest.is_file() and digest(dest) == sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f'Download: {url}', flush=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix='.partial', delete=False) as pending:
        temporary = Path(pending.name)
    try:
        request = urllib.request.Request(url, headers={'User-Agent': 'OmniCellRouter-llm-asm/0.2'})
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as output:
            length = 0
            while block := response.read(1024 * 1024):
                length += len(block)
                if length > 256 * 1024 * 1024:
                    raise ValueError('ISO build asset exceeds 256 MiB')
                output.write(block)
        if digest(temporary) != sha256:
            raise ValueError(f'Digest mismatch for {dest.name}')
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)


def setup(root):
    root = Path(root) / 'iso-assets'
    root.mkdir(parents=True, exist_ok=True)
    for relative, sha in PINS['sourceFiles'].items():
        url = f'https://raw.githubusercontent.com/NVIDIA/open-gpu-kernel-modules/{PINS["sourceCommit"]}/{relative}'
        download(url, root / 'nvidia' / relative, sha)
    firmware = root / 'gsp_ga10x.bin'
    license_file = root / 'NVIDIA-FIRMWARE-LICENSE'
    if not firmware.exists() or digest(firmware) != PINS['firmwareSha256'] or not license_file.is_file():
        package = root / 'nvidia-firmware.deb'
        download(PINS['firmwarePackage']['url'], package, PINS['firmwarePackage']['sha256'])
        # Read only the firmware and license; never execute package scripts or
        # extract arbitrary archive paths into the operator's filesystem.
        process = subprocess.Popen(['dpkg-deb', '--fsys-tarfile', str(package)], stdout=subprocess.PIPE)
        found = set()
        try:
            with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                for member in archive:
                    name = member.name.removeprefix('./')
                    if not member.isfile():
                        continue
                    if name == PINS['firmwarePath']:
                        dest, limit = firmware, 128 * 1024 * 1024
                    elif name.endswith('/copyright') and 'nvidia-firmware' in name:
                        dest, limit = license_file, 1024 * 1024
                    else:
                        continue
                    if member.size > limit:
                        raise ValueError('Oversized NVIDIA input')
                    with archive.extractfile(member) as stream:
                        data = stream.read(limit + 1)
                    if dest == firmware and hashlib.sha256(data).hexdigest() != PINS['firmwareSha256']:
                        raise ValueError('Unexpected R610 firmware')
                    with tempfile.NamedTemporaryFile(dir=root, suffix='.partial', delete=False) as pending:
                        temporary = Path(pending.name)
                        pending.write(data)
                    try:
                        temporary.replace(dest)
                    finally:
                        temporary.unlink(missing_ok=True)
                    found.add(dest)
            if process.wait() != 0 or firmware not in found or license_file not in found:
                raise ValueError('NVIDIA package lacks the expected firmware or license')
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()
            if process.stdout:
                process.stdout.close()
    (root / 'complete.json').write_text(json.dumps({'version': PINS['version'], 'sourceCommit': PINS['sourceCommit']}), encoding='utf-8')
    return firmware, root / 'nvidia'
