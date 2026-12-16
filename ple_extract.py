"""Extract Per-Layer Embedding (PLE) tensors from a Qwen4 GGUF into a sidecar GGUF."""
import argparse
import os
from pathlib import Path
import struct
import sys

GGUF_MAGIC = b'GGUF'
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_SIZES = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}


def _read_str(f) -> str:
    (length,) = struct.unpack('<Q', f.read(8))
    return f.read(length).decode('utf-8', errors='replace')


def _skip_value(f, vtype: int) -> None:
    if vtype in _SCALAR_SIZES:
        f.seek(_SCALAR_SIZES[vtype], os.SEEK_CUR)
        return
    if vtype == GGUF_TYPE_STRING:
        (length,) = struct.unpack('<Q', f.read(8))
        f.seek(length, os.SEEK_CUR)
        return
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack('<IQ', f.read(12))
        if elem_type in _SCALAR_SIZES:
            f.seek(_SCALAR_SIZES[elem_type] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
        return
    raise ValueError(f'Unsupported GGUF metadata type: {vtype}')


def _read_value(f, vtype: int):
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack('<I', f.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack('<i', f.read(4))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    _skip_value(f, vtype)
    return None


def is_ple_tensor(name: str) -> bool:
    low = name.lower()
    return 'per_layer' in low or low.startswith('ple') or '.ple' in low or '_ple' in low


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _pack_str(value: str) -> bytes:
    raw = value.encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw


def extract_ple_gguf(model_path: Path, out_path: Path) -> int:
    file_size = model_path.stat().st_size
    with model_path.open('rb') as src:
        magic = src.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f'Not a GGUF file: {model_path}')
        version, n_tensors, n_kv = struct.unpack('<IQQ', src.read(20))
        if version not in (2, 3):
            raise ValueError(f'Unsupported GGUF version: {version}')

        arch = 'qwen4exp'
        alignment = 32
        for _ in range(n_kv):
            key = _read_str(src)
            (vtype,) = struct.unpack('<I', src.read(4))
            if key == 'general.architecture' and vtype == GGUF_TYPE_STRING:
                arch = _read_value(src, vtype)
            elif key == 'general.alignment' and vtype in (GGUF_TYPE_UINT32, GGUF_TYPE_INT32):
                val = _read_value(src, vtype)
                if val and val > 0:
                    alignment = int(val)
            else:
                _skip_value(src, vtype)

        tensors = []
        for _ in range(n_tensors):
            name = _read_str(src)
            (n_dims,) = struct.unpack('<I', src.read(4))
            dims = struct.unpack(f'<{n_dims}Q', src.read(8 * n_dims))
            ggml_type, offset = struct.unpack('<IQ', src.read(12))
            tensors.append({'name': name, 'dims': dims, 'type': ggml_type, 'offset': offset})

        data_start = _align_up(src.tell(), alignment)
        by_offset = sorted(tensors, key=lambda t: t['offset'])
        for i, t in enumerate(by_offset):
            next_off = by_offset[i + 1]['offset'] if i + 1 < len(by_offset) else (file_size - data_start)
            t['byte_size'] = next_off - t['offset']

        ple_tensors = [t for t in tensors if is_ple_tensor(t['name'])]
        if not ple_tensors:
            raise ValueError(f'No PLE tensors found in {model_path.name}')

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f'{out_path.name}.tmp')
        out_align = 32
        cur_off = 0
        for t in ple_tensors:
            t['out_offset'] = cur_off
            cur_off = _align_up(cur_off + t['byte_size'], out_align)

        try:
            with tmp_path.open('wb') as dst:
                dst.write(GGUF_MAGIC)
                dst.write(struct.pack('<IQQ', 3, len(ple_tensors), 2))
                # Metadata: general.architecture, general.alignment
                dst.write(_pack_str('general.architecture') + struct.pack('<I', GGUF_TYPE_STRING) + _pack_str(arch))
                dst.write(_pack_str('general.alignment') + struct.pack('<II', GGUF_TYPE_UINT32, out_align))
                for t in ple_tensors:
                    dst.write(_pack_str(t['name']))
                    dst.write(struct.pack('<I', len(t['dims'])))
                    dst.write(struct.pack(f'<{len(t["dims"])}Q', *t['dims']))
                    dst.write(struct.pack('<IQ', t['type'], t['out_offset']))
                pad = _align_up(dst.tell(), out_align) - dst.tell()
                if pad:
                    dst.write(b'\x00' * pad)

                base_pos = dst.tell()
                for t in ple_tensors:
                    target_pos = base_pos + t['out_offset']
                    if dst.tell() < target_pos:
                        dst.write(b'\x00' * (target_pos - dst.tell()))
                    src.seek(data_start + t['offset'])
                    remaining = t['byte_size']
                    while remaining > 0:
                        chunk = src.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise EOFError(f'Unexpected EOF reading tensor {t["name"]}')
                        dst.write(chunk)
                        remaining -= len(chunk)
            tmp_path.replace(out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    return len(ple_tensors)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    count = extract_ple_gguf(Path(args.model), Path(args.out))
    print(f'Extracted {count} PLE tensor(s) -> {args.out}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print(f'extract-ple failed: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
