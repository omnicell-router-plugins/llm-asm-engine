import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ple_extract import GGUF_MAGIC, GGUF_TYPE_STRING, GGUF_TYPE_UINT32, extract_ple_gguf


def _pack_str(s: str) -> bytes:
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def _build_synthetic_gguf(path: Path, tensors: list[tuple[str, bytes]]) -> None:
    align = 32
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack('<IQQ', 3, len(tensors), 2)
    header += _pack_str('general.architecture') + struct.pack('<I', GGUF_TYPE_STRING) + _pack_str('qwen4exp')
    header += _pack_str('general.alignment') + struct.pack('<II', GGUF_TYPE_UINT32, align)
    offset = 0
    for name, payload in tensors:
        header += _pack_str(name)
        header += struct.pack('<I', 1)
        header += struct.pack('<Q', len(payload))
        header += struct.pack('<IQ', 0, offset)
        offset = ((offset + len(payload)) + align - 1) & ~(align - 1)
    pad = ((len(header) + align - 1) & ~(align - 1)) - len(header)
    header += b'\x00' * pad
    data = bytearray()
    for _, payload in tensors:
        data += payload
        p = ((len(data) + align - 1) & ~(align - 1)) - len(data)
        data += b'\x00' * p
    path.write_bytes(bytes(header) + bytes(data))


class PleExtractTests(unittest.TestCase):
    def test_extracts_only_ple_tensors_with_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'Qwen4-35B-A3B-Q4_K_M.gguf'
            out = Path(tmp) / 'Qwen4-35B-A3B-Q4_K_M-PLE.gguf'
            ple_a = b'PLE_TOKEN_EMBD_BYTES_1234567890!'
            ple_b = b'BLK0_PER_LAYER_PROJ_BYTES_987654'
            _build_synthetic_gguf(src, [
                ('token_embd.weight', b'MAIN_WEIGHTS_DO_NOT_COPY'),
                ('per_layer_token_embd.weight', ple_a),
                ('blk.0.attn_q.weight', b'ATTN_WEIGHTS_SKIP'),
                ('blk.0.per_layer_model_proj.weight', ple_b),
            ])
            count = extract_ple_gguf(src, out)
            self.assertEqual(count, 2)
            self.assertTrue(out.is_file())
            self.assertFalse(out.with_name(out.name + '.tmp').exists())
            raw = out.read_bytes()
            self.assertTrue(raw.startswith(GGUF_MAGIC))
            self.assertIn(ple_a, raw)
            self.assertIn(ple_b, raw)
            self.assertNotIn(b'MAIN_WEIGHTS_DO_NOT_COPY', raw)
            self.assertNotIn(b'ATTN_WEIGHTS_SKIP', raw)

    def test_fails_cleanly_when_no_ple_tensors_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'dense.gguf'
            out = Path(tmp) / 'dense-PLE.gguf'
            _build_synthetic_gguf(src, [('token_embd.weight', b'DENSE_ONLY')])
            with self.assertRaises(ValueError):
                extract_ple_gguf(src, out)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
