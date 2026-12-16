import hashlib
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import iso_assets


class IsoAssetTests(unittest.TestCase):
    def test_bad_download_never_publishes_a_verified_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'firmware'
            with patch.object(iso_assets.urllib.request, 'urlopen', return_value=io.BytesIO(b'wrong')):
                with self.assertRaisesRegex(ValueError, 'Digest mismatch'):
                    iso_assets.download('https://example.com/asset', dest, 'a' * 64)
            self.assertFalse(dest.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_only_verified_firmware_and_license_are_read_from_deb_data(self):
        firmware = b'\x7fELFfirmware fixture'
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w') as output:
            for name, data in [('lib/firmware/nvidia/610.43.02/gsp_ga10x.bin', firmware), ('usr/share/doc/nvidia-firmware/copyright', b'license'), ('../../escape', b'must never extract')]:
                info = tarfile.TarInfo(name); info.size = len(data)
                output.addfile(info, io.BytesIO(data))
        class Process:
            stdout = io.BytesIO(archive.getvalue())
            def wait(self): return 0
            def poll(self): return 0
        with tempfile.TemporaryDirectory() as tmp:
            pins = {**iso_assets.PINS, 'sourceFiles': {}, 'firmwareSha256': hashlib.sha256(firmware).hexdigest()}
            with patch.dict(iso_assets.PINS, pins, clear=True), patch.object(iso_assets, 'download'), patch.object(iso_assets.subprocess, 'Popen', return_value=Process()) as spawn:
                file, _ = iso_assets.setup(Path(tmp))
                self.assertEqual(file.read_bytes(), firmware)
                self.assertEqual((file.parent / 'NVIDIA-FIRMWARE-LICENSE').read_bytes(), b'license')
                self.assertIn('--fsys-tarfile', spawn.call_args.args[0])
                self.assertFalse((Path(tmp) / 'escape').exists())


if __name__ == '__main__':
    unittest.main()
