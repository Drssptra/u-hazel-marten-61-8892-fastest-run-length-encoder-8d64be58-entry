"""Fastest run-length encoder.

Reads the only file in /input (<id>.in, one line of lowercase letters)
and writes its run-length encoding to /output/<id>.out: each maximal
run becomes the letter followed by its decimal length, with no
separators (aaabbc -> a3b2c1).

Speed strategy: instead of a Python loop over letters or runs, the
whole line is treated as one big integer whose bytes are the letters,
so run boundaries and run lengths are computed for every position in
parallel with a handful of C-implemented big-int operations (SWAR --
SIMD within a register, here within a big int):

* D = X ^ (X >> 8) has a nonzero byte exactly at each run start.
* A haszero-style trick turns D into SO, a byte=1 at run starts and
  byte=0 elsewhere.  If SO is all ones, every run has length 1 and
  the answer is the line interleaved with '1's.
* E has byte=1 exactly where a letter equals the next one.  Doubling
  steps combine E with shifted copies of itself to get, at every run
  start, min(run length - 1, 16) in one byte.
* Masking X and the length bytes with the run-start mask and deleting
  the zero bytes extracts the run letters and run lengths (capped at
  17, where 17 means "longer than 16") as two short byte strings.
* The output is built by stride assignment into a preallocated
  bytearray: letters at even positions, digit characters at odd
  positions.  Runs of length 10..16 get a placeholder digit that is
  then spliced out for the two-digit count; the rare runs longer
  than 16 have their exact length measured directly in the input.
"""

import os
from itertools import chain

# Maps a capped run length (1..17) to its output digit byte:
# 1..9 -> '1'..'9', 10..17 -> placeholder byte 2 (spliced later).
DIGIT_TABLE = bytes([0] + list(range(49, 58)) + [2] * 246)

# Two-digit counts for run lengths 10..16, indexed by length.
COUNTS = (b"",) * 10 + (b"10", b"11", b"12", b"13", b"14", b"15", b"16")


def expand_run(s, pos, letter):
    """Exact length of the run of `letter` starting at s[pos].

    The run is known to be longer than 16.  Doubling probes followed
    by a binary search, each probe a C-level bytes comparison.
    """
    n = len(s)
    unit = bytes([letter])
    lo = 17
    hi = 34
    while pos + hi <= n and s[pos:pos + hi] == unit * hi:
        lo = hi
        hi *= 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if pos + mid <= n and s[pos:pos + mid] == unit * mid:
            lo = mid
        else:
            hi = mid
    return lo


def encode(s):
    """Run-length encode a bytes line of lowercase letters."""
    n = len(s)
    if n < 2:
        return s + b"1" if n else b""
    if s[0] == s[-1] == s[n // 2] and s == s[:1] * n:
        # One single run, e.g. 900000 f's -> f900000.
        return s[:1] + str(n).encode()

    x = int.from_bytes(s, "big")
    diff = x ^ (x >> 8)  # nonzero byte exactly at each run start
    ones = int.from_bytes(b"\x01" * n, "big")  # byte 1 everywhere

    # starts: byte 1 at run starts, byte 0 elsewhere.  diff bytes are
    # all < 128 (xor of two lowercase letters, or the first letter),
    # so (diff + 0x7f..) | diff sets the high bit of a byte exactly
    # where diff is nonzero, with no carry between bytes (diff bytes
    # are already < 128, so no masking is needed before the add).
    starts = (((diff + ones * 127) | diff) >> 7) & ones

    if starts == ones:
        # Every run has length 1: interleave the line with '1's.
        out = bytearray(2 * n)
        out[0::2] = s
        out[1::2] = b"1" * n
        return bytes(out)

    start_mask = starts * 255  # byte 0xff at run starts, else 0
    # equal: byte 1 where s[i] == s[i + 1], else 0 (last byte 0).
    equal = ones - ((starts << 8) & ones) - 1  # shifted bytes are 0/1

    # lengths: byte at each run start = min(run length - 1, 16).
    # over2 has byte 1 where the run continuing at that position is
    # longer than 2, over4 where longer than 4, over8 where longer
    # than 8; each doubling step adds the capped count from the
    # position half a run ahead, masked to where the run is long
    # enough for that count to belong to it.
    over2 = equal & (equal << 8)
    lengths = equal + over2  # min(run length - 1, 2)
    if over2:
        over4 = over2 & (over2 << 16)
        lengths = lengths + ((lengths << 16) & (over2 * 255))  # cap 4
        if over4:
            over8 = over4 & (over4 << 32)
            lengths = lengths + ((lengths << 32) & (over4 * 255))  # cap 8
            if over8:
                lengths = lengths + ((lengths << 64) & (over8 * 255))  # cap 16

    # Extract run letters and capped run lengths (1..17, where 17
    # means longer than 16): keep only run-start bytes, delete zeros.
    letters = (x & start_mask).to_bytes(n, "big").translate(
        None, delete=b"\x00")
    values = ((lengths + starts) & start_mask).to_bytes(n, "big").translate(
        None, delete=b"\x00")

    digits = values.translate(DIGIT_TABLE)
    base = bytearray(2 * len(letters))
    base[0::2] = letters
    base[1::2] = digits
    if b"\x02" not in digits:
        # Every run is at most 9 long; the stride layout is final.
        return bytes(base)

    if 17 not in values:
        # All two-digit counts are exact (10..16): split the base at
        # the placeholders and join the pieces back with the counts.
        pieces = base.split(b"\x02")
        long_values = values.translate(
            None, delete=b"\x01\x02\x03\x04\x05\x06\x07\x08\x09")
        counts = map(COUNTS.__getitem__, long_values)
        return b"".join(chain.from_iterable(zip(pieces, counts))) + pieces[-1]

    # Some runs are longer than 16: splice each placeholder out in a
    # Python loop over just the two-digit-or-longer runs, measuring
    # the exact length of the over-16 runs in the input.  Each such
    # run is found by searching for 17 copies of its letter starting
    # after the previous over-16 run; the first match is its start,
    # because every run in between is at most 16 long.
    pieces = []
    prev = 0
    start = 0
    search_from = 0
    while True:
        idx = digits.find(b"\x02", start)
        if idx < 0:
            break
        value = values[idx]
        pieces.append(bytes(base[prev:2 * idx + 1]))
        if value < 17:
            pieces.append(COUNTS[value])
        else:
            letter = letters[idx]
            pos = s.find(bytes([letter]) * 17, search_from)
            run_length = expand_run(s, pos, letter)
            pieces.append(str(run_length).encode())
            search_from = pos + run_length
        prev = 2 * idx + 2
        start = idx + 1
    pieces.append(bytes(base[prev:]))
    return b"".join(pieces)


def main():
    name = os.listdir("/input")[0]
    stem = name[:-3] if name.endswith(".in") else name
    with open("/input/" + name, "rb") as handle:
        line = handle.read().rstrip(b"\r\n")
    with open("/output/" + stem + ".out", "wb") as handle:
        handle.write(encode(line))


if __name__ == "__main__":
    main()
