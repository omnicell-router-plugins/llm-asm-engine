"""Minimal pure-stdlib GGUF metadata reader (no llama.cpp or third-party deps).

Only the leading key/value metadata region is parsed; tensor data is never
read. Used at startup to load the model's own ``tokenizer.chat_template`` so
the tool bridge can render requests with the model-provided template instead
of a built-in snapshot.
"""
import struct

MAGIC = b'GGUF'
_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_ARRAY = 9
_STRING = 8
_U32 = struct.Struct('<I')
_U64 = struct.Struct('<Q')


class GgufError(ValueError):
    pass


def _read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise GgufError('Truncated GGUF metadata')
    return data


def _read_u32(handle):
    return _U32.unpack(_read_exact(handle, 4))[0]


def _read_u64(handle):
    return _U64.unpack(_read_exact(handle, 8))[0]


def _read_string(handle):
    length = _read_u64(handle)
    if length > 1 << 31:
        raise GgufError('Implausible GGUF string length')
    return _read_exact(handle, length).decode('utf-8', 'replace')


def _skip(handle, kind, depth=0):
    if depth > 8:
        raise GgufError('GGUF metadata nesting is too deep')
    if kind in _SCALAR:
        handle.seek(_SCALAR[kind], 1)
        return
    if kind == _STRING:
        handle.seek(_read_u64(handle), 1)
        return
    if kind == _ARRAY:
        element = _read_u32(handle)
        count = _read_u64(handle)
        if element in _SCALAR:
            handle.seek(_SCALAR[element] * count, 1)
            return
        if element == _STRING:
            for _ in range(count):
                handle.seek(_read_u64(handle), 1)
            return
        for _ in range(count):
            _skip(handle, element, depth + 1)
        return
    raise GgufError('Unknown GGUF metadata type: %d' % kind)


def _read_value(handle, kind, depth=0):
    if depth > 8:
        raise GgufError('GGUF metadata nesting is too deep')
    if kind == _STRING:
        return _read_string(handle)
    if kind in _SCALAR:
        size = _SCALAR[kind]
        raw = _read_exact(handle, size)
        fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<B', 10: '<Q', 11: '<q', 12: '<d'}[kind]
        value = struct.unpack(fmt, raw)[0]
        return bool(value) if kind == 7 else value
    if kind == _ARRAY:
        element = _read_u32(handle)
        count = _read_u64(handle)
        return [_read_value(handle, element, depth + 1) for _ in range(count)]
    raise GgufError('Unknown GGUF metadata type: %d' % kind)


def read_gguf_metadata(path, keys):
    """Return ``{key: value}`` for the requested metadata keys present in *path*.

    Raises GgufError when the file is not a readable GGUF header.
    """
    wanted = set(keys)
    found = {}
    with open(path, 'rb') as handle:
        header = _read_exact(handle, 4)
        if header != MAGIC:
            raise GgufError('Not a GGUF file: ' + str(path))
        version = _read_u32(handle)
        if version not in (1, 2, 3):
            raise GgufError('Unsupported GGUF version: %d' % version)
        _read_u64(handle)  # tensor count
        kv_count = _read_u64(handle)
        for _ in range(kv_count):
            key = _read_string(handle)
            kind = _read_u32(handle)
            if key in wanted and kind == _STRING:
                value = _read_string(handle)
                if key not in found:
                    found[key] = value
            else:
                _skip(handle, kind)
    return found


def read_chat_template(path):
    """Return ``tokenizer.chat_template`` from a GGUF file, or None when absent."""
    return read_gguf_metadata(path, ['tokenizer.chat_template']).get('tokenizer.chat_template')
