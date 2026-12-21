"""Exercise the grouped checker's route offsets independently of the GPU benchmark."""

import struct
import unittest

from check_grouped import decode_routes


def record_ids(i):
    return tuple((17 * i + j) % 256 for j in range(320))


def fixture(version, flags=0):
    # One prefill record, a skipped decode record and two measured records.
    data = bytearray(struct.pack("<8s6I2Q", b"STBLRTRC", version, flags, 40, 256, 8, 31, 1, 3))
    strings = [b"model", b"workload", b"", b"revision", b"options"]
    if version == 2:
        strings.append(b"test sample")
    for value in strings:
        data.extend(struct.pack("<I", len(value)) + value)
    data.extend(bytes(40 * 256 * 4))
    offsets = []
    for i in range(4):
        offsets.append(len(data))
        data.extend(struct.pack("<II", 31 + i, int(i > 0)))
        if version == 2:
            data.extend(struct.pack("<ii", 121234 + i, -1 if i == 3 else 42123))
        data.extend(struct.pack("<320H", *record_ids(i)))
        for bit in (2, 4):
            if flags & bit:
                data.extend(bytes(40 * 256 * 4))
    # The C++ reader verifies CRC32C. Here only the trailer's size matters.
    data.extend(bytes(4))
    return data, offsets[2]


class GroupedTraceTest(unittest.TestCase):
    def test_versions_and_score_fields(self):
        for version in (1, 2):
            for flags in range(8):
                with self.subTest(version=version, flags=flags):
                    data, _ = fixture(version, flags)
                    self.assertEqual(decode_routes(data, 1, 2), [record_ids(2), record_ids(3)])
                    self.assertEqual(decode_routes(data, 0, 3)[0], record_ids(1))

    def test_header_and_bounds(self):
        data, _ = fixture(2)
        for offset, value in ((8, 3), (12, 8), (48, 4097)):
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                bad = data.copy()
                struct.pack_into("<I", bad, offset, value)
                decode_routes(bad, 1, 2)
        with self.assertRaisesRegex(ValueError, "trace size"):
            decode_routes(data[:-1], 1, 2)
        with self.assertRaisesRegex(ValueError, "trace window"):
            decode_routes(data, 1, 3)

    def test_record_checks(self):
        for index, value in ((0, 31), (1, 0), (2, -1), (3, -2)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                data, offset = fixture(2)
                struct.pack_into("<i", data, offset + 4 * index, value)
                decode_routes(data, 1, 2)
        for version in (1, 2):
            for value in (256, record_ids(2)[1]):
                with self.subTest(version=version, value=value), self.assertRaises(ValueError):
                    data, offset = fixture(version)
                    struct.pack_into("<H", data, offset + (16 if version == 2 else 8), value)
                    decode_routes(data, 1, 2)


if __name__ == "__main__":
    unittest.main()
