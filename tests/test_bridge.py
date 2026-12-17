import argparse
import importlib.util
from pathlib import Path
import tempfile
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
spec = importlib.util.spec_from_file_location('bridge', Path(__file__).resolve().parents[1] / 'bridge.py')
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


class OfficialBridgeTests(unittest.TestCase):
    def test_install_hint_matches_host_package_manager(self):
        base = [('git', 'git'), ('nasm', 'nasm')]
        cases = [
            ('ID=ubuntu\nID_LIKE=debian\n', (), 'apt', base, 'apt-get install -y git nasm'),
            ('ID="centos"\nID_LIKE="rhel fedora"\nVERSION_ID="7"\n', (), 'yum', base, 'yum install -y git nasm'),
            ('ID="centos"\nID_LIKE="rhel fedora"\nVERSION_ID="9"\n', ('dnf',), 'dnf', base, 'dnf install -y git nasm'),
            ('ID=rocky\nID_LIKE="rhel centos fedora"\n', ('dnf', 'yum'), 'dnf', base, 'dnf install -y git nasm'),
            ('ID=arch\n', (), 'pacman', [('git', 'git'), ('python3', 'python3')], 'pacman -S --noconfirm git python'),
            ('ID=alpine\n', (), 'apk', base, 'apk add --no-cache git nasm'),
            ('ID="opensuse-leap"\nID_LIKE="suse opensuse"\n', (), 'zypper', base, 'zypper install -y git nasm'),
        ]
        for os_release, binaries, manager, missing, expected in cases:
            self.assertEqual(bridge.detect_package_manager(os_release, lambda name, b=binaries: name in b), manager)
            self.assertEqual(bridge.install_build_tools_hint(missing, manager), expected)
        self.assertEqual(bridge.detect_package_manager('', lambda name: name == 'apt-get'), 'apt')
        self.assertEqual(bridge.detect_package_manager('', lambda name: False), 'unknown')
        self.assertEqual(bridge.install_build_tools_hint(base, 'unknown'), 'install these packages with your system package manager: git nasm')

    def test_source_refuses_unpinned_revision_without_running_any_command(self):
        with patch.object(bridge, 'run') as run:
            with self.assertRaises(ValueError):
                bridge.source(Path('/unused'), 'main')
            run.assert_not_called()

    def test_fork_source_origin_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'source').mkdir()
            with patch.object(bridge.shutil, 'which', return_value='/usr/bin/tool'), patch.object(bridge.subprocess, 'check_output', return_value='https://github.com/ryasrk/llm.asm.git\n'), patch.object(bridge, 'run') as run:
                with self.assertRaisesRegex(RuntimeError, 'not alesha-pro'):
                    bridge.source(root, 'a' * 40)
                run.assert_not_called()

    def test_install_builds_linux_target_and_publishes_only_after_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'source'
            binaries = src / '00-engine/bin'
            binaries.mkdir(parents=True)
            for name in ('llm-asm', 'asm-llm-server', 'asm-llm-gpu', 'qwen35', 'multi-arch'):
                file = binaries / name
                file.write_bytes(b'ELF')
                file.chmod(0o755)
            with patch.object(bridge, 'source', return_value=src), patch.object(bridge, 'run') as run:
                bridge.install(argparse.Namespace(root=root, revision='a' * 40))
                self.assertIn('linux', run.call_args.args[0])
                self.assertTrue((root / 'runtime.json').is_file())
            with patch.object(bridge, 'source', return_value=src), patch.object(bridge, 'run', side_effect=RuntimeError('compile failed')):
                with self.assertRaises(RuntimeError):
                    bridge.install(argparse.Namespace(root=root, revision='a' * 40))
                self.assertFalse((root / 'runtime.json').exists())

    def test_iso_maps_gguf_ple_and_hardware_target_without_shell_path_interpolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model $(must-not-run).gguf'
            ple = root / "PLE 'quoted'.gguf"
            firmware = root / 'firmware.bin'
            for file in (model, ple, firmware):
                file.write_bytes(b'fixture')
            out = root / 'output.iso'
            a = argparse.Namespace(root=root, model=model, ple=ple, out=out, revision='a' * 40, target='nvidia-ad10x', firmware=firmware, nvidia_source=root)
            def build(args, **kwargs):
                self.assertIn('TARGET=nvidia-ad10x', args)
                self.assertIn('build/manifest.inc', args)
                self.assertNotIn(str(model), ' '.join(map(str, args)))
                self.assertTrue(any(str(arg).startswith('PLE_GGUF=') for arg in args))
                product = kwargs['cwd'] / Path(next(str(arg).split('=', 1)[1] for arg in args if str(arg).startswith('ISO_OUT=')))
                product.write_bytes(b'bootable ISO fixture')
            with patch.object(bridge, 'source', return_value=root), patch.object(bridge.shutil, 'which', return_value='/usr/bin/tool'), patch.object(bridge, 'prepare_manifest'), patch.object(bridge, 'inspect_model', return_value={'architecture': 'qwen35', 'shard_count': '1'}), patch.object(bridge.subprocess, 'run', return_value=argparse.Namespace(returncode=0)), patch.object(bridge, 'verify_iso'), patch.object(bridge, 'run', side_effect=build):
                bridge.iso(a)
                self.assertEqual(out.read_bytes(), b'bootable ISO fixture')
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    bridge.iso(a)

    def test_iso_failure_publishes_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model.gguf'; model.write_bytes(b'GGUF')
            firmware = root / 'gsp.bin'; firmware.write_bytes(b'firmware')
            a = argparse.Namespace(root=root, model=model, ple=None, out=root / 'result.iso', revision='a' * 40, target='nvidia-ga10x', firmware=firmware, nvidia_source=root)
            with patch.object(bridge, 'source', return_value=root), patch.object(bridge.shutil, 'which', return_value='/usr/bin/tool'), patch.object(bridge, 'prepare_manifest'), patch.object(bridge, 'inspect_model', return_value={'architecture': 'qwen35', 'shard_count': '1'}), patch.object(bridge, 'run', side_effect=RuntimeError('upstream failed')):
                with self.assertRaises(RuntimeError):
                    bridge.iso(a)
                self.assertFalse(a.out.exists())

    def test_wrong_firmware_is_refused_before_any_manifest_is_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            firmware = root / 'gsp.bin'; firmware.write_bytes(b'\x7fELFwrong')
            model = root / 'model.gguf'; model.write_bytes(b'GGUF')
            with self.assertRaisesRegex(ValueError, 'differs'):
                bridge.prepare_manifest(root / 'build', model, firmware)
            self.assertFalse((root / 'build/manifest.inc').exists())

    def test_iso_payload_extents_are_verified_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / 'model.gguf'; model.write_bytes(b'GGUF')
            iso = root / 'model.iso'
            superblock = 104 * 1024 * 1024
            with iso.open('wb') as stream:
                stream.seek(16 * 2048 + 1); stream.write(b'CD001')
                stream.seek(superblock); stream.write(struct.pack('<8sQQQQ', b'ASMLGGUF', 4, superblock + 4096, 0, 0))
                stream.seek(superblock + 4096); stream.write(b'GGUF')
            bridge.verify_iso(iso, model)
            with iso.open('r+b') as stream:
                stream.truncate(superblock + 4096 + 3)
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                bridge.verify_iso(iso, model)

    def test_fresh_git_checkout_checks_out_before_diffing_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            def run(args):
                calls.append(list(map(str, args)))
            absent_head = type('Result', (), {'returncode': 1, 'stdout': ''})()
            with patch.object(bridge.shutil, 'which', return_value='/tool'), patch.object(bridge.subprocess, 'check_output', return_value=bridge.REPOSITORY), patch.object(bridge.subprocess, 'run', return_value=absent_head), patch.object(bridge, 'run', side_effect=run):
                bridge.source(root, 'a' * 40)
            checkout = next(i for i, args in enumerate(calls) if 'checkout' in args)
            diff = next(i for i, args in enumerate(calls) if 'diff' in args)
            self.assertLess(checkout, diff)


if __name__ == '__main__':
    unittest.main()
