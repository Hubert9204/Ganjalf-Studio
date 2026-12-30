# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the processor of an Arduino (AVR), to run a compiled program without a board.

Every instruction becomes a Python function once, the first time it is reached. The half-carry flag is not kept: no
compiler reads it. What is around the processor (pins, clock, serial line) is in firmware_run.py, which is told of
every reading and writing of a register.
"""

from __future__ import annotations

import struct
from typing import Callable, Optional

SPL, SPH, SREG = 0x5D, 0x5E, 0x5F
C, Z, N, V, S, H, T, I = range(8)
_IO_END = 0x200


class Stuck(Exception):
    """The program did not come back within the instructions it was given."""


class Unknown(Exception):
    """An instruction this processor has not, or a jump out of the program."""


class Elf:
    """What is needed of a compiled program: its memory image and where each function is."""

    def __init__(self, data: bytes):
        if data[:6] != b"\x7fELF\x01\x01" or struct.unpack_from("<H", data, 18)[0] != 83:
            raise ValueError("not a program for an AVR")
        phoff, shoff = struct.unpack_from("<II", data, 28)
        phsize, phnum, shsize, shnum = struct.unpack_from("<HHHH", data, 42)
        flash = bytearray()
        for i in range(phnum):
            kind, offset, _, load, size = struct.unpack_from("<IIIII", data, phoff + i * phsize)
            if kind != 1 or not size or load >= 0x800000:
                continue
            if len(flash) < load + size:
                flash.extend(b"\xff" * (load + size - len(flash)))
            flash[load : load + size] = data[offset : offset + size]
        self.flash = bytes(flash)
        self.symbols: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        self.functions: list[tuple[int, int, str]] = []
        sections = [
            struct.unpack_from("<IIIIIIIIII", data, shoff + i * shsize) for i in range(shnum)
        ]
        for section in sections:
            if section[1] != 2:
                continue
            names = sections[section[6]][4]
            for at in range(section[4], section[4] + section[5], 16):
                name, value, size, info = struct.unpack_from("<IIIB", data, at)
                end = data.index(b"\0", names + name)
                text = data[names + name : end].decode("ascii", "replace")
                if not text:
                    continue
                self.symbols.setdefault(text, value)
                self.sizes.setdefault(text, size)
                if info & 15 == 2 and size:
                    self.functions.append((value, value + size, text))
        self.functions.sort()

    def function_at(self, address: int) -> str:
        return next((name for start, end, name in self.functions if start <= address < end), "")


class Cpu:
    def __init__(
        self,
        flash: bytes,
        ram_end: int,
        far: bool = False,
    ):
        self.flash = flash + b"\xff" * (len(flash) % 2)
        self.words = struct.unpack(f"<{len(self.flash) // 2}H", self.flash)
        self.d = bytearray(ram_end + 1)
        self.f = [0] * 8
        self.pc = 0
        self.ram_end = ram_end
        self.pc_bytes = 3 if far else 2
        self.count = 0
        self.code: list[Optional[Callable[[], int]]] = [None] * len(self.words)
        self.hooks: dict[int, Callable[[], Optional[int]]] = {}
        # Told of what the program reads and writes outside its own memory.
        self.read_io: Callable[[int], int] = lambda a: self.d[a]
        self.write_io: Callable[[int, int], None] = lambda a, v: self.d.__setitem__(a, v)
        self.busy: Callable[[int], None] = lambda cycles: None
        self.set_sp(ram_end)

    # -- the parts used from outside

    def sp(self) -> int:
        return self.d[SPL] | self.d[SPH] << 8

    def set_sp(self, value: int) -> None:
        self.d[SPL], self.d[SPH] = value & 255, value >> 8 & 255

    def push(self, value: int) -> None:
        at = self.sp()
        self.d[at] = value
        self.set_sp(at - 1)

    def pop(self) -> int:
        at = self.sp() + 1
        self.set_sp(at)
        return self.d[at]

    def push_pc(self, pc: int) -> None:
        for shift in range(0, 8 * self.pc_bytes, 8):
            self.push(pc >> shift & 255)

    def pop_pc(self) -> int:
        value = 0
        for _ in range(self.pc_bytes):
            value = value << 8 | self.pop()
        return value

    def word(self, register: int) -> int:
        return self.d[register] | self.d[register + 1] << 8

    def set_word(self, register: int, value: int) -> None:
        self.d[register], self.d[register + 1] = value & 255, value >> 8 & 255

    def long(self, register: int) -> int:
        return int.from_bytes(self.d[register : register + 4], "little")

    def set_long(self, register: int, value: int) -> None:
        self.d[register : register + 4] = (value & 0xFFFFFFFF).to_bytes(4, "little")

    def sreg(self) -> int:
        return sum(bit << i for i, bit in enumerate(self.f))

    def set_sreg(self, value: int) -> None:
        self.f[:] = [value >> i & 1 for i in range(8)]

    def load(self, a: int) -> int:
        if a >= _IO_END or a < 32:
            if a > self.ram_end:
                raise Unknown(f"it reads the memory at {a:#x}, which is not there")
            return self.d[a]
        if a == SREG:
            return self.sreg()
        return self.d[a] if a in (SPL, SPH) or a >= self.io_end else self.read_io(a)

    def store(self, a: int, v: int) -> None:
        if a >= _IO_END or a < 32:
            if a > self.ram_end:
                raise Unknown(f"it writes the memory at {a:#x}, which is not there")
            self.d[a] = v
        elif a == SREG:
            self.set_sreg(v)
        elif a in (SPL, SPH) or a >= self.io_end:
            self.d[a] = v
        else:
            self.write_io(a, v)

    io_end = 0x100

    def run(self, until: int, most: int) -> None:
        """Until the program counter is ``until``, at most ``most`` instructions."""
        code, pc, left = self.code, self.pc, most
        try:
            while pc != until:
                step = code[pc]
                if step is None:
                    step = code[pc] = self._made(pc)
                pc = step()
                left -= 1
                if left < 0:
                    self.pc = pc
                    raise Stuck
        except IndexError:
            self.pc = 0
            raise Unknown("it jumps out of the program") from None
        finally:
            self.count += most - left
        self.pc = pc

    def call(self, address: int, most: int) -> None:
        """Run one function to its end, as an interrupt does, and leave everything else as it was."""
        kept, flags, pc = bytes(self.d[:32]), self.f[:], self.pc
        back = len(self.words) - 1
        self.push_pc(back)
        self.pc = address
        self.run(back, most)
        self.d[:32], self.f[:], self.pc = kept, flags, pc

    # -- the instructions

    def _made(self, pc: int) -> Callable[[], int]:
        hook = self.hooks.get(pc)
        if hook is None:
            return self._decode(pc)
        plain = self._decode(pc)

        def step() -> int:
            # A hook takes the place of the function, or lets it go on.
            to = hook()
            return plain() if to is None else to

        return step

    def _length(self, pc: int) -> int:
        w = self.words[pc]
        two = w & 0xFE0F in (0x9000, 0x9200) or w & 0xFE0C == 0x940C
        return 2 if two else 1

    def _decode(self, pc: int) -> Callable[[], int]:  # noqa: PLR0911, PLR0912, PLR0915
        w, d, f, nx = self.words[pc], self.d, self.f, pc + 1
        rd, rr = w >> 4 & 31, (w >> 5 & 16) | (w & 15)
        hi, k8 = 16 + (w >> 4 & 15), (w >> 4 & 0xF0) | (w & 15)
        top = w >> 10

        def logic(v: int) -> None:
            f[Z], f[N], f[V], f[S] = v == 0, v >> 7, 0, v >> 7

        def sub(a: int, b: int, carry: int, keep_z: bool) -> int:
            r = a - b - carry
            v = r & 255
            f[C] = r < 0
            n = f[N] = v >> 7
            o = f[V] = ((a ^ b) & (a ^ v)) >> 7
            f[S] = n ^ o
            f[Z] = (v == 0 and f[Z]) if keep_z else v == 0
            return v

        def add(a: int, b: int, carry: int) -> int:
            r = a + b + carry
            v = r & 255
            f[C] = r > 255
            n = f[N] = v >> 7
            o = f[V] = ((a ^ v) & (b ^ v)) >> 7
            f[S] = n ^ o
            f[Z] = v == 0
            return v

        def product(value: int, shift: bool = False) -> int:
            value &= 0xFFFF
            f[C] = value >> 15
            if shift:
                value = value << 1 & 0xFFFF
            f[Z] = value == 0
            d[0], d[1] = value & 255, value >> 8
            return nx

        def signed(v: int) -> int:
            return v - 256 if v > 127 else v

        if w == 0:
            return lambda: nx
        if w >> 8 == 0x01:
            a, b = (w >> 4 & 15) * 2, (w & 15) * 2

            def movw() -> int:
                d[a], d[a + 1] = d[b], d[b + 1]
                return nx

            return movw
        if w >> 8 == 0x02:
            a, b = 16 + (w >> 4 & 15), 16 + (w & 15)
            return lambda: product(signed(d[a]) * signed(d[b]))
        if w >> 8 == 0x03:
            a, b, kind = 16 + (w >> 4 & 7), 16 + (w & 7), (w >> 6 & 2) | (w >> 3 & 1)
            if kind == 0:
                return lambda: product(signed(d[a]) * d[b])
            if kind == 1:
                return lambda: product(d[a] * d[b], True)
            if kind == 2:
                return lambda: product(signed(d[a]) * signed(d[b]), True)
            return lambda: product(signed(d[a]) * d[b], True)
        if top in (0x01, 0x05):  # cpc, cp

            def compare() -> int:
                sub(d[rd], d[rr], f[C] if top == 1 else 0, top == 1)
                return nx

            return compare
        if top in (0x02, 0x06):  # sbc, sub

            def subtract() -> int:
                d[rd] = sub(d[rd], d[rr], f[C] if top == 2 else 0, top == 2)
                return nx

            return subtract
        if top in (0x03, 0x07):  # add (lsl), adc (rol)

            def plus() -> int:
                d[rd] = add(d[rd], d[rr], f[C] if top == 7 else 0)
                return nx

            return plus
        skip = nx + (self._length(nx) if nx < len(self.words) else 1)
        if top == 0x04:
            return lambda: skip if d[rd] == d[rr] else nx
        if top == 0x08:

            def and_() -> int:
                v = d[rd] = d[rd] & d[rr]
                logic(v)
                return nx

            return and_
        if top == 0x09:

            def eor() -> int:
                v = d[rd] = d[rd] ^ d[rr]
                logic(v)
                return nx

            return eor
        if top == 0x0A:

            def or_() -> int:
                v = d[rd] = d[rd] | d[rr]
                logic(v)
                return nx

            return or_
        if top == 0x0B:

            def mov() -> int:
                d[rd] = d[rr]
                return nx

            return mov
        nib = w >> 12
        if nib == 3:

            def cpi() -> int:
                sub(d[hi], k8, 0, False)
                return nx

            return cpi
        if nib in (4, 5):
            if nib == 5 and k8 == 1:
                # subi r,1; sbci r,0; (sbci r,0;) brne back: the wait of _delay_ms, all at once.
                ends = pc + 1
                chain = [hi]
                while (
                    ends < len(self.words)
                    and self.words[ends] >> 12 == 4
                    and not self.words[ends] & 0x0F0F
                ):
                    chain.append(16 + (self.words[ends] >> 4 & 15))
                    ends += 1
                back = self.words[ends] if ends < len(self.words) else 0
                if len(chain) > 1 and back == 0xF401 | (-(ends - pc) - 1 & 0x7F) << 3:

                    def wait() -> int:
                        left = sum(d[r] << 8 * i for i, r in enumerate(chain)) or 1 << 8 * len(
                            chain
                        )
                        self.busy(left * (len(chain) + 2))
                        for r in chain:
                            d[r] = 0
                        f[C], f[Z], f[N], f[V], f[S] = 0, 1, 0, 0, 0
                        return ends + 1

                    return wait

            def subi() -> int:
                d[hi] = sub(d[hi], k8, f[C] if nib == 4 else 0, nib == 4)
                return nx

            return subi
        if nib == 6:

            def ori() -> int:
                v = d[hi] = d[hi] | k8
                logic(v)
                return nx

            return ori
        if nib == 7:

            def andi() -> int:
                v = d[hi] = d[hi] & k8
                logic(v)
                return nx

            return andi
        load, store = self.load, self.store
        if w & 0xD000 == 0x8000:  # ldd, std with Y or Z and a distance
            q, base = (w >> 8 & 0x20) | (w >> 7 & 0x18) | (w & 7), 28 if w & 8 else 30
            if w & 0x200:

                def std() -> int:
                    store((d[base] | d[base + 1] << 8) + q, d[rd])
                    return nx

                return std

            def ldd() -> int:
                a = (d[base] | d[base + 1] << 8) + q
                d[rd] = d[a] if _IO_END <= a <= self.ram_end else load(a)
                return nx

            return ldd
        if w & 0xFC00 == 0x9000:
            return self._memory(pc, w & 15, rd, bool(w & 0x200))
        if w & 0xFE08 == 0x9400 or w & 0xFE0F in (0x940A,):
            return self._single(pc, w & 15, rd)
        if w & 0xFF0F == 0x9408:
            bit, value = w >> 4 & 7, not w & 0x80

            def flag() -> int:
                f[bit] = int(value)
                return nx

            return flag
        if w & 0xFE0E == 0x940C or w & 0xFE0E == 0x940E:
            to = ((w >> 3 & 0x3E) | (w & 1)) << 16 | self.words[nx]
            if w & 2:

                def call() -> int:
                    self.push_pc(pc + 2)
                    return to

                return call
            return lambda: to
        if w in (0x9508, 0x9518):

            def ret() -> int:
                if w & 0x10:
                    f[I] = 1
                return self.pop_pc()

            return ret
        if w in (0x9409, 0x9419, 0x9509, 0x9519):

            def indirect() -> int:
                to = d[30] | d[31] << 8
                if w & 0x10:
                    to |= d[0x5C] << 16
                if w & 0x100:
                    self.push_pc(nx)
                return to

            return indirect
        if w in (0x9588, 0x9598, 0x95A8, 0x95E8, 0x95F8):  # sleep, break, wdr, spm
            return lambda: nx
        if w in (0x95C8, 0x95D8):
            return self._from_flash(pc, 0, w == 0x95D8, False)
        if w >> 9 == 0x4B:  # adiw, sbiw
            r, k, less = 24 + (w >> 3 & 6), (w >> 2 & 0x30) | (w & 15), bool(w & 0x100)
            after = self.words[nx] if nx < len(self.words) else 0
            if less and k == 1 and after == 0xF7F1:

                def spin() -> int:  # sbiw r,1; brne back
                    self.busy(4 * (self.word(r) or 0x10000))
                    d[r] = d[r + 1] = 0
                    f[C], f[Z], f[N], f[V], f[S] = 0, 1, 0, 0, 0
                    return nx + 1

                return spin

            def wide() -> int:
                a = d[r] | d[r + 1] << 8
                v = a - k if less else a + k
                f[C] = v < 0 or v > 0xFFFF
                v &= 0xFFFF
                n = f[N] = v >> 15
                o = f[V] = (a & ~v if less else v & ~a) >> 15 & 1
                f[S], f[Z] = n ^ o, v == 0
                d[r], d[r + 1] = v & 255, v >> 8
                return nx

            return wide
        if w >> 10 == 0x26:  # cbi, sbic, sbi, sbis
            a, mask, kind = 0x20 + (w >> 3 & 31), 1 << (w & 7), w >> 8 & 3
            if kind == 0:

                def cbi() -> int:
                    store(a, load(a) & ~mask & 255)
                    return nx

                return cbi
            if kind == 2:

                def sbi() -> int:
                    store(a, load(a) | mask)
                    return nx

                return sbi
            want = mask if kind == 3 else 0
            return lambda: skip if load(a) & mask == want else nx
        if top == 0x27:
            return lambda: product(d[rd] * d[rr])
        if nib == 11:
            a = 0x20 + ((w >> 5 & 0x30) | (w & 15))
            if w & 0x800:

                def out() -> int:
                    store(a, d[rd])
                    return nx

                return out

            def in_() -> int:
                d[rd] = load(a)
                return nx

            return in_
        if nib in (12, 13):
            k = w & 0xFFF
            to = nx + (k - 0x1000 if k & 0x800 else k)
            if nib == 12:
                return lambda: to

            def rcall() -> int:
                self.push_pc(nx)
                return to

            return rcall
        if nib == 14:

            def ldi() -> int:
                d[hi] = k8
                return nx

            return ldi
        if w >> 11 == 0x1E:
            k, bit, want = w >> 3 & 127, w & 7, not w & 0x400
            to = nx + (k - 128 if k & 64 else k)
            if want:
                return lambda: to if f[bit] else nx
            return lambda: nx if f[bit] else to
        if w >> 11 == 0x1F and not w & 8:
            bit, mask, kind = w & 7, 1 << (w & 7), w >> 9 & 3
            if kind == 0:

                def bld() -> int:
                    d[rd] = d[rd] | mask if f[T] else d[rd] & ~mask & 255
                    return nx

                return bld
            if kind == 1:

                def bst() -> int:
                    f[T] = d[rd] >> bit & 1
                    return nx

                return bst
            want = mask if kind == 3 else 0
            return lambda: skip if d[rd] & mask == want else nx

        def unknown() -> int:
            raise Unknown(f"the instruction {w:#06x} at {pc * 2:#x}")

        return unknown

    def _memory(self, pc: int, how: int, rd: int, write: bool) -> Callable[[], int]:
        d, nx, load, store = self.d, pc + 1, self.load, self.store
        if how == 0:  # lds, sts
            a = self.words[nx]
            after = nx + 1
            if write:

                def sts() -> int:
                    store(a, d[rd])
                    return after

                return sts

            def lds() -> int:
                d[rd] = load(a)
                return after

            return lds
        if how == 15:
            if write:

                def push() -> int:
                    self.push(d[rd])
                    return nx

                return push

            def pop() -> int:
                d[rd] = self.pop()
                return nx

            return pop
        if how in (4, 5, 6, 7) and not write:
            return self._from_flash(pc, rd, how > 5, bool(how & 1))
        base = {1: 30, 2: 30, 9: 28, 10: 28, 12: 26, 13: 26, 14: 26}.get(how)
        if base is None:

            def unknown() -> int:
                raise Unknown(f"the instruction {self.words[pc]:#06x} at {pc * 2:#x}")

            return unknown
        after_, before = how in (1, 9, 13), how in (2, 10, 14)

        def move() -> int:
            a = d[base] | d[base + 1] << 8
            if before:
                a = a - 1 & 0xFFFF
            if write:
                store(a, d[rd])
            else:
                value = load(a)
            to = a + 1 & 0xFFFF if after_ else a
            d[base], d[base + 1] = to & 255, to >> 8
            if not write:
                d[rd] = value
            return nx

        return move

    def _from_flash(self, pc: int, rd: int, far: bool, step: bool) -> Callable[[], int]:
        d, flash = self.d, self.flash

        def lpm() -> int:
            a = d[30] | d[31] << 8 | (d[0x5B] << 16 if far else 0)
            value = flash[a] if a < len(flash) else 255
            if step:
                a += 1
                d[30], d[31] = a & 255, a >> 8 & 255
                if far:
                    d[0x5B] = a >> 16
            d[rd] = value
            return pc + 1

        return lpm

    def _single(self, pc: int, what: int, rd: int) -> Callable[[], int]:
        d, f, nx = self.d, self.f, pc + 1

        def done(v: int, carry: Optional[int], overflow: Optional[int]) -> int:
            d[rd] = v
            n = f[N] = v >> 7
            f[Z] = v == 0
            if carry is not None:
                f[C] = carry
            o = f[V] = n ^ f[C] if overflow is None else overflow
            f[S] = n ^ o
            return nx

        if what == 0:
            return lambda: done(255 - d[rd], 1, 0)
        if what == 1:

            def neg() -> int:
                v = -d[rd] & 255
                return done(v, int(v != 0), int(v == 128))

            return neg
        if what == 2:

            def swap() -> int:
                d[rd] = (d[rd] << 4 | d[rd] >> 4) & 255
                return nx

            return swap
        if what == 3:

            def inc() -> int:
                v = d[rd] + 1 & 255
                return done(v, None, int(v == 128))

            return inc
        if what == 5:
            return lambda: done(d[rd] >> 1 | d[rd] & 128, d[rd] & 1, None)
        if what == 6:
            return lambda: done(d[rd] >> 1, d[rd] & 1, None)
        if what == 7:
            return lambda: done(d[rd] >> 1 | f[C] << 7, d[rd] & 1, None)
        if what == 10:

            def dec() -> int:
                v = d[rd] - 1 & 255
                return done(v, None, int(v == 127))

            return dec

        def unknown() -> int:
            raise Unknown(f"the instruction {self.words[pc]:#06x} at {pc * 2:#x}")

        return unknown
