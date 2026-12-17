"""Official source build and per-model UEFI ISO export. No inference shim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import zlib
from iso_assets import PINS, setup as setup_iso_assets

REPOSITORY = 'https://github.com/alesha-pro/llm.asm.git'


def run(argv, **kwargs):
    print('+ ' + ' '.join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), check=True, **kwargs)


DEBIAN_FAMILY = {'debian', 'ubuntu', 'linuxmint', 'pop', 'raspbian', 'kali', 'elementary', 'zorin', 'deepin', 'devuan'}
RHEL_FAMILY = {'rhel', 'redhat', 'centos', 'fedora', 'rocky', 'almalinux', 'ol', 'amzn', 'oracle', 'scientific', 'cloudlinux'}
ARCH_FAMILY = {'arch', 'manjaro', 'endeavouros', 'garuda', 'artix'}
SUSE_FAMILY = {'suse', 'opensuse', 'opensuse-leap', 'opensuse-tumbleweed', 'sles', 'sled'}
ALPINE_FAMILY = {'alpine'}
PACKAGE_OVERRIDES = {'pacman': {'python3': 'python'}}


def parse_os_release(content):
    fields = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        fields[key] = value
    return fields


def _read_os_release():
    for file in ('/etc/os-release', '/usr/lib/os-release'):
        try:
            with open(file, encoding='utf-8') as stream:
                return stream.read()
        except OSError:
            continue
    return ''


def detect_package_manager(os_release=None, has_binary=None):
    """Match the host distro (Ubuntu/Debian, CentOS/RHEL, Arch, Alpine, SUSE)
    to its native package manager; never spawns anything."""
    text = _read_os_release() if os_release is None else os_release
    probe = (lambda name: shutil.which(name) is not None) if has_binary is None else has_binary
    fields = parse_os_release(text)
    ident = fields.get('ID', '').lower()
    tokens = {ident, *fields.get('ID_LIKE', '').lower().split()}
    tokens.discard('')
    if tokens & DEBIAN_FAMILY:
        return 'apt'
    if tokens & RHEL_FAMILY:
        return 'dnf' if probe('dnf') else 'yum'
    if tokens & ARCH_FAMILY:
        return 'pacman'
    if tokens & ALPINE_FAMILY:
        return 'apk'
    if tokens & SUSE_FAMILY:
        return 'zypper'
    for binary, manager in (('apt-get', 'apt'), ('dnf', 'dnf'), ('yum', 'yum'),
                            ('pacman', 'pacman'), ('apk', 'apk'), ('zypper', 'zypper')):
        if probe(binary):
            return manager
    return 'unknown'


def install_build_tools_hint(missing, manager=None):
    chosen = detect_package_manager() if manager is None else manager
    overrides = PACKAGE_OVERRIDES.get(chosen, {})
    packages = []
    for tool, package in missing:
        name = overrides.get(tool, package)
        if name not in packages:
            packages.append(name)
    names = ' '.join(packages)
    commands = {
        'apt': f'apt-get install -y {names}',
        'dnf': f'dnf install -y {names}',
        'yum': f'yum install -y {names}',
        'pacman': f'pacman -S --noconfirm {names}',
        'apk': f'apk add --no-cache {names}',
        'zypper': f'zypper install -y {names}',
    }
    return commands.get(chosen, f'install these packages with your system package manager: {names}')


def source(root, revision):
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('A full pinned upstream commit is required')
    required = (('git', 'git'), ('make', 'make'), ('nasm', 'nasm'), ('ld', 'binutils'), ('python3', 'python3'), ('awk', 'gawk'))
    missing = [(tool, package) for tool, package in required if not shutil.which(tool)]
    if missing:
        tools = ', '.join(tool for tool, _ in missing)
        raise RuntimeError(f'Missing build tools: {tools}. Install them first: {install_build_tools_hint(missing)}')
    src = root / 'source'
    if not src.exists():
        root.mkdir(parents=True, exist_ok=True)
        run(['git', 'init', src])
        run(['git', '-C', src, 'remote', 'add', 'origin', REPOSITORY])
    remote = subprocess.check_output(['git', '-C', src, 'remote', 'get-url', 'origin'], text=True).strip()
    if remote.removesuffix('.git') != REPOSITORY.removesuffix('.git'):
        raise RuntimeError('Source origin is not alesha-pro/llm.asm; use a fresh output root')
    head = subprocess.run(['git', '-C', src, 'rev-parse', '--verify', 'HEAD'], capture_output=True, text=True)
    if head.returncode == 0:
        run(['git', '-C', src, 'diff', '--exit-code', 'HEAD'])
    if head.returncode != 0 or head.stdout.strip() != revision:
        run(['git', '-C', src, 'fetch', '--depth', '1', 'origin', revision])
    run(['git', '-C', src, 'checkout', '--detach', revision])
    run(['git', '-C', src, 'diff', '--exit-code', 'HEAD'])
    return src


def install(a):
    root = Path(a.root).resolve()
    marker = root / 'runtime.json'
    marker.unlink(missing_ok=True)
    src = source(root, a.revision)
    # linux excludes firmware-dependent EFI targets. No libcuda, pip or PTX.
    run(['make', '-C', src / '00-engine', 'linux', 'TARGET=nvidia-ga10x'])
    for name in ('llm-asm', 'asm-llm-server', 'asm-llm-gpu', 'qwen35', 'multi-arch'):
        file = src / '00-engine/bin' / name
        if not file.is_file() or not os.access(file, os.X_OK):
            raise RuntimeError(f'Missing executable: {file}')
    pending = marker.with_suffix('.tmp')
    pending.write_text(json.dumps({'repository': 'alesha-pro/llm.asm', 'revision': a.revision}), encoding='utf-8')
    pending.replace(marker)


def iso(a):
    if not a.model or not a.out:
        raise ValueError('ISO export requires --model and --out')
    model = Path(a.model).resolve(strict=True)
    out = Path(a.out).resolve()
    if out.exists():
        raise ValueError('Output already exists; choose a new ISO output path')
    if not model.is_file() or model.suffix.lower() != '.gguf':
        raise ValueError('Official GPU ISO export requires a GGUF')
    if not a.firmware or not a.nvidia_source:
        firmware_default, source_default = setup_iso_assets(Path(a.root))
        a.firmware = a.firmware or str(firmware_default)
        a.nvidia_source = a.nvidia_source or str(source_default)
    firmware = Path(a.firmware).resolve(strict=True)
    nvidia = Path(a.nvidia_source).resolve(strict=True)
    for tool in ('mkfs.fat', 'mmd', 'mcopy', 'xorriso'):
        if not shutil.which(tool):
            raise RuntimeError(f'Missing ISO tool: {tool} (dosfstools, mtools, xorriso)')
    src = source(Path(a.root).resolve(), a.revision)
    facts = inspect_model(src, model)
    if facts.get('architecture') not in ('qwen35', 'qwen35moe', 'qwen4exp') or facts.get('shard_count') != '1':
        raise ValueError('The official GPU ISO builder requires a single-file Qwen3.5 or Qwen4 GGUF')
    if facts.get('architecture') == 'qwen4exp' and not a.ple:
        raise ValueError('Qwen4 ISO export requires its matching --ple GGUF')
    out.parent.mkdir(parents=True, exist_ok=True)
    # Upstream Make recipes interpolate these values into shell commands.
    # Safe symlink names keep arbitrary operator paths out of those commands.
    baremetal = src / '00-engine/baremetal'
    build = baremetal / 'build'
    build.mkdir(parents=True, exist_ok=True)
    required = model.stat().st_size + (Path(a.ple).stat().st_size if a.ple else 0) + 110 * 1024 * 1024
    same_disk = build.stat().st_dev == out.parent.stat().st_dev
    if shutil.disk_usage(build).free < required * (2 if same_disk else 1) or shutil.disk_usage(out.parent).free < required:
        raise ValueError('Insufficient disk space for the staged and published ISO')
    with tempfile.TemporaryDirectory(prefix='ocr-iso-', dir=build) as workspace:
        stage = Path(workspace)
        relative_stage = stage.relative_to(baremetal)
        (stage / 'model.gguf').symlink_to(model)
        (stage / 'nvidia').symlink_to(nvidia, target_is_directory=True)
        prepare_manifest(src / '00-engine/baremetal/build', model, firmware)
        # Upstream's legacy fixtures.py pins an unrelated ASML CPU model.
        # The GPU loader skips that first manifest entry and loads the GGUF
        # from the ISO's ASMLGGUF superblock instead. Supply its actual firmware
        # manifest directly and mark that generated target as already satisfied.
        args = ['make', '-o', 'build/manifest.inc', 'iso', f'GGUF={relative_stage / "model.gguf"}',
                f'NVIDIA={relative_stage / "nvidia"}',
                f'TARGET={a.target}', f'ISO_OUT={relative_stage / "model.iso"}']
        # NASM 2.16 has neither relocation warning class; passing upstream's
        # 2.17 suppression flags under -Werror makes an otherwise valid build fail.
        probe = stage / 'probe.asm'
        probe.write_text('bits 64\n', encoding='ascii')
        compiler = subprocess.run(['nasm', '-Wall', '-Werror', '-w-reloc-abs-dword', '-w-reloc-abs-qword',
                                   '-f', 'bin', '-o', os.devnull, str(probe)], capture_output=True, text=True)
        if compiler.returncode:
            if 'unknown warning name' not in compiler.stderr:
                raise RuntimeError(f'NASM preflight failed: {compiler.stderr}')
            args.append('EFI_RELOC_FLAGS=')
        if a.ple:
            (stage / 'ple.gguf').symlink_to(Path(a.ple).resolve(strict=True))
            args.append(f'PLE_GGUF={relative_stage / "ple.gguf"}')
        run(args, cwd=baremetal)
        product = stage / 'model.iso'
        if not product.is_file() or product.stat().st_size == 0:
            raise RuntimeError('Upstream did not produce an ISO')
        verify_iso(product, model, Path(a.ple) if a.ple else None)
        with tempfile.NamedTemporaryFile(prefix=out.name + '.', suffix='.partial', dir=out.parent, delete=False) as pending:
            partial = Path(pending.name)
        try:
            shutil.copyfile(product, partial)
            # Publish without overwriting an output created by a concurrent export.
            os.link(partial, out)
        finally:
            partial.unlink(missing_ok=True)
    print(f'UEFI ISO: {out}', flush=True)


def prepare_manifest(build, model, firmware):
    digest = hashlib.sha256()
    crc = length = 0
    with firmware.open('rb') as stream:
        if stream.read(4) != b'\x7fELF':
            raise ValueError('GSP firmware must be an ELF file')
        stream.seek(0)
        while block := stream.read(1024 * 1024):
            digest.update(block)
            crc = zlib.crc32(block, crc)
            length += len(block)
    if digest.hexdigest() != PINS['firmwareSha256']:
        raise ValueError('GSP firmware differs from the R610 610.43.02 release pinned by upstream')
    build.mkdir(parents=True, exist_ok=True)
    payload = build / 'GSP.DAT'
    payload.unlink(missing_ok=True)
    payload.symlink_to(firmware)
    (build / 'manifest.inc').write_text(
        f'    dd 0x46554747, 0\n    dq {model.stat().st_size}\n'
        '    dw __utf16__(`MODEL.DAT`),0\n    align 8, db 0\n'
        f'    dd 0x464c457f, 0x{crc:08x}\n    dq {length}\n'
        '    dw __utf16__(`GSP.DAT`),0\n    align 8, db 0\n', encoding='ascii')


def inspect_model(src, model):
    cli = src / '00-engine/runtime/cli'
    run(['make', '-C', cli])
    result = subprocess.check_output([str(cli / 'build/llm-asm'), 'inspect', str(model)], text=True)
    return dict(line.split('=', 1) for line in result.splitlines() if '=' in line)


def verify_iso(file, model, ple=None):
    with file.open('rb') as stream:
        stream.seek(16 * 2048 + 1)
        if stream.read(5) != b'CD001':
            raise ValueError('Invalid ISO9660 descriptor')
        stream.seek(104 * 1024 * 1024)
        data = stream.read(40)
        if len(data) != 40:
            raise ValueError('Missing GGUF ISO superblock')
        magic, size, offset, ple_size, ple_offset = struct.unpack('<8sQQQQ', data)
        if magic != b'ASMLGGUF' or size != model.stat().st_size or offset != 104 * 1024 * 1024 + 4096:
            raise ValueError('ISO model extent does not match the input')
        if ple_size != (ple.stat().st_size if ple else 0) or (ple_size and ple_offset < offset + size):
            raise ValueError('ISO PLE extent does not match the input')
        if file.stat().st_size < max(offset + size, ple_offset + ple_size):
            raise ValueError('Truncated ISO payload')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('install', 'iso', 'setup-iso'))
    parser.add_argument('--root', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--model')
    parser.add_argument('--ple')
    parser.add_argument('--out')
    parser.add_argument('--firmware')
    parser.add_argument('--nvidia-source')
    parser.add_argument('--target', choices=('nvidia-ga10x', 'nvidia-ad10x'), default='nvidia-ga10x')
    args = parser.parse_args()
    if sys.platform == 'linux':
        try:
            os.setpgrp()
        except PermissionError:
            pass
        if os.getpgrp() != os.getpid():
            raise RuntimeError('Cannot isolate the build process group')
        def stop(*_):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            os.killpg(os.getpgrp(), signal.SIGTERM)
            sys.exit(143)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
    # Serialize separate CLI invocations too: two exports must not overwrite
    # each other's target-dependent EFI intermediates in the source build.
    import fcntl
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'build.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('another build is already using this root')
        if args.action == 'setup-iso':
            setup_iso_assets(root)
        else:
            {'install': install, 'iso': iso}[args.action](args)


if __name__ == '__main__':
    main()
