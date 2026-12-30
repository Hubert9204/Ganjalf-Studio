# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: runs an Arduino program without the board, on a clock of its own, and says what its pins do.

A program that compiles may still do nothing: a pause counted from the wrong moment, a threshold on the wrong
side. Here the compiled program itself runs (avr.py), with the numbers of its processor: an ``int`` of 16 bits
overflows as on the board. Around it are only what the Arduino core offers: pins, analog inputs, millis() and delay(),
the serial line, attachInterrupt(). Time passes only here, so six hours take a second, and the same run always gives
the same answer. While nothing happens the clock jumps to the moment when the program does something else.

It runs as a program of its own, so that the server never waits for it:
``python -I firmware_run.py request.json``, and the answer is JSON on the standard output.
"""

from __future__ import annotations

import bisect
import json
import sys
from pathlib import Path
from typing import Any, Optional

if __package__:
    from . import avr
else:  # started by its path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import avr  # type: ignore[no-redef]

SECOND = 1_000_000
_LOOKS_BACK = (
    0,
    137,
    271,
    389,
    523,
    641,
    811,
    947,
    1723,
    3391,
    6777,
)  # milliseconds, in step with no blinking
# How many instructions one passage of loop(), and a whole request, may take.
PASS_MOST = 6_000_000
REQUEST_MOST = 90_000_000
_ADC, _ADCSRA, _ADMUX = 0x78, 0x7A, 0x7C
_SPSR, _SPDR = 0x4D, 0x4E
_EECR, _EEDR, _EEARL = 0x3F, 0x40, 0x41

CHIPS: dict[str, dict] = {
    "atmega328p": {"ram": 0x8FF, "analog": 14, "interrupts": {0: 2, 1: 3}},
    "atmega168": {"ram": 0x4FF, "analog": 14, "interrupts": {0: 2, 1: 3}},
    "atmega2560": {
        "ram": 0x21FF,
        "analog": 54,
        "far": True,
        "io": 0x200,
        "interrupts": {0: 2, 1: 3, 2: 21, 3: 20, 4: 19, 5: 18},
    },
    "atmega32u4": {"ram": 0xAFF, "analog": 18, "interrupts": {0: 3, 1: 2, 2: 0, 3: 1, 4: 7}},
}
# The interrupts the Arduino core uses for itself; those of the program itself are not run.
_CORE_VECTORS = {
    "atmega328p": {1, 2, 7, 16, 18, 19, 24},
    "atmega168": {1, 2, 7, 16, 18, 19, 24},
    "atmega2560": {1, 2, 3, 4, 5, 6, 7, 8, 13, 23, 25, 26, 36, 37, 39, 51, 52, 54, 55},
    "atmega32u4": {1, 2, 3, 4, 7, 10, 11, 23, 25, 26, 32, 36},
}


class Waits(Exception):
    """It waits for something that never comes."""


class Different(Exception):
    """Looking ahead, the program does something: no need to see the rest."""


def pin_name(pin: int, analog: int) -> str:
    return f"A{pin - analog}" if pin >= analog else f"D{pin}"


class Board:
    def __init__(self, elf: avr.Elf, chip: str, inputs: dict, functions: list, serial: list):
        self.elf, self.chip, self.about = elf, chip, CHIPS[chip]
        self.analog = self.about["analog"]
        self.cpu = avr.Cpu(elf.flash, self.about["ram"], bool(self.about.get("far")))
        self.cpu.io_end = self.about.get("io", 0x100)
        self.cpu.read_io, self.cpu.write_io, self.cpu.busy = self._read, self._write, self._busy
        self.t = 0
        self.events: list[tuple[int, int, Any]] = []
        self.serial: list[tuple[int, int]] = []
        # What repeats: from when, to when, how long, and which of the events are one turn of it.
        self.cycles: list[tuple[int, int, int, int]] = []
        self.shown: dict[int, Any] = {}
        self.other: dict[int, Any] = {}  # a pin whose level is made by a timer: PWM or a tone
        self.handlers: dict[int, tuple[int, int]] = {}
        self.pending: list[int] = []
        self.eeprom: dict[int, int] = {}
        self.inputs = {pin: sorted(steps) for pin, steps in inputs.items()}
        self.typed = sorted(serial)
        self.taken = 0
        self.read_pins: set[int] = set()
        self.read_analog: set[int] = set()
        self.floating: set[int] = set()
        self.not_pwm: set[int] = set()
        self.i2c: set[int] = set()
        self.lowest = self.about["ram"]
        self.clock_used = False
        self.clock_calls = self.polls = 0
        self.in_handler = False
        self._tables()
        self._hooks(functions)

    # -- what is known of the program

    def _table(self, name: str, size: int) -> Optional[list[int]]:
        at = self.elf.symbols.get(name)
        if at is None:
            return None
        length = self.elf.sizes.get(name) or 0
        data = self.elf.flash[at : at + length]
        return [int.from_bytes(data[i : i + size], "little") for i in range(0, len(data), size)]

    def _tables(self) -> None:
        ports = self._table("digital_pin_to_port_PGM", 1)
        masks = self._table("digital_pin_to_bit_mask_PGM", 1)
        outs = self._table("port_to_output_PGM", 2)
        modes = self._table("port_to_mode_PGM", 2)
        ins = self._table("port_to_input_PGM", 2)
        if not (ports and masks and (outs or modes or ins)):
            # The program goes to the ports by itself: the pins of the Uno and the Nano.
            ports = [4] * 8 + [2] * 6 + [3] * 6
            masks = [1 << i for i in (*range(8), *range(6), *range(6))]
            outs = [0, 0, 0x25, 0x28, 0x2B]
        size = max(map(len, filter(None, (outs, modes, ins))))
        base = [
            (outs[i] if outs else 0) or (modes[i] + 1 if modes else 0) or (ins[i] + 2 if ins else 0)
            for i in range(size)
        ]
        self.pins: dict[int, tuple[int, int]] = {
            pin: (base[port], mask)
            for pin, (port, mask) in enumerate(zip(ports, masks))
            if port < len(base) and base[port] > 2
        }
        self.at_port: dict[int, list[int]] = {}
        for pin, (port, _) in self.pins.items():
            self.at_port.setdefault(port, []).append(pin)
        self.is_input = {port - 2: port for port in self.at_port}
        self.is_output = {a: port for port in self.at_port for a in (port, port - 1)}
        timers = self._table("digital_pin_to_timer_PGM", 1) or []
        self.pwm_pins = {pin for pin, timer in enumerate(timers) if timer}

    def _hooks(self, functions: list) -> None:
        def put(name: str, action) -> None:
            address = self.elf.symbols.get(name)
            if address is not None and address < len(self.elf.flash):
                self.cpu.hooks[address // 2] = action

        def instead(action):
            def step() -> int:
                action()
                return self.cpu.pop_pc()

            return step

        c = self.cpu
        put("init", instead(lambda: c.f.__setitem__(avr.I, 1)))
        put("millis", instead(lambda: c.set_long(22, self._clock() // 1000)))
        put("micros", instead(lambda: c.set_long(22, self._clock() & ~3)))
        put("delay", instead(lambda: self._pass(c.long(22) * 1000)))
        put("delayMicroseconds", instead(lambda: self._pass(c.word(24))))
        put("yield", instead(lambda: None))
        put("analogRead", instead(lambda: c.set_word(24, self._sampled(c.d[24]))))
        put("analogReference", instead(lambda: None))
        put("analogWrite", self._analog_write)
        put("digitalWrite", self._digital_write)
        put("digitalRead", self._digital_read)
        put("attachInterrupt", instead(self._attach))
        put("detachInterrupt", instead(lambda: self.handlers.pop(c.d[24], None)))
        put("pulseIn", instead(self._pulse))
        put("pulseInLong", instead(self._pulse))
        put("_Z4tonehjm", instead(self._tone))
        put("_Z6noToneh", instead(lambda: self._set_other(c.d[24], None)))
        for line in ("14HardwareSerial", "7Serial_"):
            put(f"_ZN{line}5beginEmh", instead(lambda: None))
            put(f"_ZN{line}5beginEm", instead(lambda: None))
            put(f"_ZN{line}3endEv", instead(lambda: None))
            put(f"_ZN{line}5flushEv", instead(lambda: None))
            put(f"_ZN{line}5writeEh", instead(self._serial_out))
            put(f"_ZN{line}17availableForWriteEv", instead(lambda: c.set_word(24, 63)))
            put(f"_ZN{line}9availableEv", instead(lambda: c.set_word(24, self._typed())))
            put(f"_ZN{line}4readEv", instead(lambda: c.set_word(24, self._typed_char(True))))
            put(f"_ZN{line}4peekEv", instead(lambda: c.set_word(24, self._typed_char(False))))
        put("_ZN7Serial_cvbEv", instead(lambda: c.d.__setitem__(24, 1)))
        put("_ZN10USBDevice_6attachEv", instead(lambda: None))
        put("twi_init", instead(lambda: None))
        put("twi_writeTo", instead(self._twi_write))
        put("twi_readFrom", instead(self._twi_read))
        self.missing: list[str] = []
        for one in functions:
            self._function(one, instead)

    def _function(self, one: dict, instead) -> None:
        """A function of the program, usually the one that reads a sensor, that answers what the test says."""
        name, kind, steps = one["function"], one["type"], sorted(one["steps"])
        part = f"{len(name)}{name}"
        found = [
            start for start, _, symbol in self.elf.functions if symbol == name or part in symbol
        ]
        if not found:
            self.missing.append(name)

        def answer() -> None:
            value = _at(steps, self.t)
            value = steps[0][1] if value is None and steps else value or 0
            self._pass(200)
            if kind == "float":
                self.cpu.set_long(22, int.from_bytes(avr.struct.pack("<f", float(value)), "little"))
            elif kind == "long":
                self.cpu.set_long(22, int(value))
            else:
                self.cpu.set_word(24, int(value) & 0xFFFF)

        for address in found:
            self.cpu.hooks[address // 2] = instead(answer)

    # -- the clock

    def _next_input(self, after: int) -> Optional[int]:
        times = [
            steps[i][0]
            for steps in (*self.inputs.values(), self.typed, *self.function_steps)
            if (i := bisect.bisect_right(steps, after, key = lambda step: step[0])) < len(steps)
        ]
        return min(times, default = None)

    function_steps: list = []

    def _pass(self, microseconds: int) -> None:
        """Time goes by, and what comes from outside in the meantime calls its interrupt."""
        end = self.t + microseconds
        while self.handlers and not self.in_handler:
            at = self._next_input(self.t)
            if at is None or at > end:
                break
            before = {number: self._level(self._interrupt_pin(number)) for number in self.handlers}
            self.t = at
            for number, (_, mode) in list(self.handlers.items()):
                was, now = before[number], self._level(self._interrupt_pin(number))
                if was != now and (mode == 1 or (mode == 3) == bool(now) and mode in (2, 3)):
                    self.pending.append(number)
            self._serve()
        self.t = max(self.t, end)
        self._serve()

    def _jump(self, to: int) -> None:
        """To a moment when something comes from outside: its interrupt is called."""
        self.t = to - 1
        self._pass(1)

    def _interrupt_pin(self, number: int) -> int:
        return self.about["interrupts"].get(number, -1)

    def _serve(self) -> None:
        if self.in_handler or not self.cpu.f[avr.I]:
            return
        while self.pending:
            number = self.pending.pop(0)
            if number not in self.handlers:
                continue
            self.in_handler = True
            try:
                self.cpu.call(self.handlers[number][0], PASS_MOST)
            finally:
                self.in_handler = False

    def _busy(self, cycles: int) -> None:
        self._pass(cycles // 16)

    def _clock(self) -> int:
        self._note_stack()
        self.clock_used = True
        self.clock_calls += 1
        if self.clock_calls > 50:  # it waits here for some time to go by
            self._pass(1000 if self.clock_calls < 3000 else 20_000)
        return self.t

    def _polled(self) -> None:
        """An input read again and again in the same passage: nothing else can change it but the world."""
        self.polls += 1
        if self.polls > 2000 and not self.clock_used:
            at = self._next_input(self.t)
            if at is None or at > self.until:
                raise Waits
            self.polls = 0
            self._pass(at - self.t)

    until = 0
    looking = False

    def _note_stack(self) -> None:
        self.lowest = min(self.lowest, self.cpu.sp())

    # -- pins

    def _given(self, pin: int) -> Any:
        return _at(self.inputs.get(pin, ()), self.t)

    def _level(self, pin: int) -> int:
        value = self._given(pin)
        if value is None:
            port, mask = self.pins.get(pin, (0, 0))
            pulled = bool(port and self.cpu.d[port] & mask)
            if not pulled:
                self.floating.add(pin)
            return int(pulled)
        return int(value >= 512) if pin >= self.analog else int(bool(value))

    def _read(self, a: int) -> int:
        d = self.cpu.d
        port = self.is_input.get(a)
        if port is not None:
            value = 0
            for pin in self.at_port[port]:
                mask = self.pins[pin][1]
                if d[port - 1] & mask:
                    value |= d[port] & mask
                elif self._asked is None or self._asked == pin:
                    value |= mask * self._level(pin)
                    if self._asked == pin:
                        self.read_pins.add(pin)
            self._pass(1)
            self._polled()
            return value
        if a == _ADCSRA:
            return d[a] & ~0x40 | 0x10
        if a in (_ADC, _ADC + 1):
            value = self._sampled(d[_ADMUX] & 15)
            value = value << 6 if d[_ADMUX] & 0x20 else value
            return value >> 8 if a == _ADC + 1 else value & 255
        if a == _SPSR:
            return d[a] | 0x80
        if a == _EECR:
            return d[a] & ~2
        if a == 0x49 and self.chip == "atmega32u4":
            return d[a] | 1
        if a in (0xC0, 0xC8, 0xD0, 0x130):
            return d[a] | 0x60
        return d[a]

    _asked: Optional[int] = None

    def _write(self, a: int, v: int) -> None:
        d = self.cpu.d
        if a in self.is_input:  # writing a one to PINx turns the output over
            port = self.is_input[a]
            self._write(port, d[port] ^ v)
            return
        if a == _EECR:
            at = d[_EEARL] | d[_EEARL + 1] << 8
            if v & 1:
                d[_EEDR] = self.eeprom.get(at, 255)
            if v & 2:
                self.eeprom[at] = d[_EEDR]
            d[a] = v & ~3
            return
        d[a] = v
        port = self.is_output.get(a)
        if port is not None:
            for pin in self.at_port[port]:
                self._show(pin)

    def _show(self, pin: int) -> None:
        port, mask = self.pins[pin]
        if not self.cpu.d[port - 1] & mask:
            value = None
        else:
            value = self.other.get(pin)
            if value is None:
                value = int(bool(self.cpu.d[port] & mask))
        if self.shown.get(pin) != value:
            if self.looking:
                raise Different
            self.shown[pin] = value
            self.events.append((self.t, pin, value))

    def _set_other(self, pin: int, value: Any) -> None:
        if value is None:
            self.other.pop(pin, None)
        else:
            self.other[pin] = value
        if pin in self.pins:
            self._show(pin)

    def _digital_write(self) -> None:
        self._note_stack()
        pin = self.cpu.d[24]
        self.other.pop(pin, None)
        self._pass(4)

    def _digital_read(self) -> Optional[int]:
        pin = self.cpu.d[24]
        if pin not in self.pins:
            return None
        port, mask = self.pins[pin]
        self.read_pins.add(pin)
        self._pass(4)
        self._polled()
        value = self.cpu.d[port] & mask if self.cpu.d[port - 1] & mask else self._level(pin)
        self.cpu.set_word(24, int(bool(value)))
        return self.cpu.pop_pc()

    def _analog_write(self) -> None:
        pin, value = self.cpu.d[24], self.cpu.word(22)
        if 0 < value < 255:
            if pin in self.pwm_pins or not self.pwm_pins:
                self.other[pin] = f"PWM {value}"
                port, mask = self.pins.get(pin, (0, 0))
                if port:
                    self.cpu.d[port - 1] |= mask
                    self._show(pin)
            else:
                self.not_pwm.add(pin)

    def _sampled(self, channel: int) -> int:
        pin = channel if channel >= self.analog else self.analog + channel
        self.read_analog.add(pin)
        value = self._given(pin)
        if value is None:
            self.floating.add(pin)
            value = 0
        self._pass(112)
        self._polled()
        return max(0, min(1023, int(value)))

    def _tone(self) -> None:
        pin, tone, long = self.cpu.d[24], self.cpu.word(22), self.cpu.long(18)
        self._set_other(pin, f"tone {tone} Hz")
        if long and pin in self.pins:
            self.events.append((self.t + long * 1000, pin, 0))
            self.other.pop(pin, None)
            self.shown[pin] = 0

    def _pulse(self) -> None:
        self._pass(self.cpu.long(18))
        self.cpu.set_long(22, 0)

    def _attach(self) -> None:
        number = self.cpu.d[24]
        self.handlers[number] = (self.cpu.word(22), self.cpu.word(20))
        self.read_pins.add(self._interrupt_pin(number))

    # -- the serial line and I2C

    def _serial_out(self) -> None:
        self._note_stack()
        if self.looking:
            raise Different
        if len(self.serial) < 200_000:
            self.serial.append((self.t, self.cpu.d[22]))
        self.cpu.set_word(24, 1)

    def _typed(self) -> int:
        self._polled()
        here = bisect.bisect_right(self.typed, self.t, key = lambda step: step[0])
        return max(0, here - self.taken)

    def _typed_char(self, take: bool) -> int:
        if not self._typed():
            return 0xFFFF
        value = self.typed[self.taken][1]
        self.taken += take
        return value

    def _twi_write(self) -> None:
        self.i2c.add(self.cpu.d[24])
        self._pass(25 * (self.cpu.d[20] + 1))
        self.cpu.d[24] = 0

    def _twi_read(self) -> None:
        self.i2c.add(self.cpu.d[24])
        at, size = self.cpu.word(22), self.cpu.d[20]
        self.cpu.d[at : at + size] = bytes(size)
        self._pass(25 * (size + 1))
        self.cpu.d[24] = size

    # -- a run

    def _key(self) -> tuple:
        """All that the program remembers from one passage of loop() to the next."""
        d, sp = self.cpu.d, self.cpu.sp()
        end = self._heap_end()
        return (
            bytes(d[self.data_start : end]),
            bytes(d[sp + 1 :]),
            bytes(d[2:18]) + bytes(d[28:30]) + bytes(d[0x20 : self.cpu.io_end]),
            tuple(sorted(self.other.items())),
            tuple(self.handlers.items()),
            tuple(self.pending),
            tuple(sorted(self.shown.items())),
            self.taken,
            tuple(self.eeprom.items()),
        )

    def _heap_end(self) -> int:
        at = self.elf.symbols.get("__brkval")
        end = self.elf.symbols.get("__bss_end", self.elf.symbols.get("_end", 0)) & 0xFFFF
        return max(end, self.cpu.word(at & 0xFFFF)) if at else end

    def _save(self) -> tuple:
        return (
            bytes(self.cpu.d), self.cpu.f[:], self.cpu.pc, self.t, len(self.events), len(self.serial),
            dict(self.shown), dict(self.other), dict(self.handlers), self.pending[:], dict(self.eeprom), self.taken,
        )  # fmt: skip

    def _restore(self, kept: tuple) -> None:
        d, f, self.cpu.pc, self.t, events, serial = kept[:6]
        self.cpu.d[:], self.cpu.f[:] = d, f
        del self.events[events:]
        del self.serial[serial:]
        self.shown, self.other, self.handlers = dict(kept[6]), dict(kept[7]), dict(kept[8])
        self.pending, self.eeprom, self.taken = kept[9][:], dict(kept[10]), kept[11]

    def _loop(self, quantum: int) -> tuple[bool, bytes]:
        """One passage of loop(): (whether anything but the time is different, what it wrote)."""
        before, events, written = self._key(), len(self.events), len(self.serial)
        self.clock_used, self.clock_calls, self.polls = False, 0, 0
        loop = self.cpu.pc
        step = self.cpu.code[loop] or self.cpu._made(loop)
        self.cpu.code[loop] = step
        self.cpu.pc = step()
        self.cpu.run(loop, PASS_MOST)
        self._pass(quantum)
        said = bytes(value for _, value in self.serial[written:])
        return len(self.events) > events or self._key() != before, said

    def run(self, seconds: float, most: int) -> dict:
        """From power-on. What stops it before ``seconds`` is said in the answer."""
        end = self.until = int(seconds * SECOND)
        cpu, symbols = self.cpu, self.elf.symbols
        self.data_start = (symbols.get("__data_start", 0x100) & 0xFFFF) or 0x100
        answer: dict = {}
        begun = cpu.count
        quantum = 100 if "micros" in symbols else 1000
        where = "setup()"
        try:
            if "loop" not in symbols:
                raise avr.Unknown("there is no loop() in it")
            cpu.run(symbols["loop"] // 2, PASS_MOST)
            where = "loop()"
            self._loops(end, quantum, begun + most)
        except avr.Stuck:
            answer["stuck"] = (
                f"it never comes back from {where}: it goes round for ever{self._inside()}"
            )
        except Waits:
            answer["stuck"] = (
                f"it waits for ever in {where}{self._inside()}: no input given changes any more"
            )
        except avr.Unknown as exc:
            answer["stuck"] = f"it breaks in {where}{self._inside()}: {exc}"
        answer["simulated_s"] = round(min(self.t, end) / SECOND, 3)
        if self.t < end and "stuck" not in answer:
            answer["stopped"] = "it did so much that only this part of the time was simulated"
        free = self.lowest - self._heap_end()
        if free < 80:
            answer["memory"] = (
                f"only {max(0, free)} bytes of RAM were left: it may overwrite its own data"
            )
        return answer

    def _inside(self) -> str:
        name = self.elf.function_at(self.cpu.pc * 2)
        return f" (in {name})" if name and name not in ("loop", "setup", "main") else ""

    def _loops(self, end: int, quantum: int, most: int) -> None:
        last, changed_at, gap, restless = b"", self.t, 0, 0
        while self.t < end and self.cpu.count < most:
            kept, key, start, events = self._save(), self._key(), self.t, len(self.events)
            changed, said = self._loop(quantum)
            if self.t >= end:
                return
            following = min(self._next_input(start) or end, end)
            took = self.t - start
            same = self._key() == key
            if same and not self.clock_used and took > quantum and following > self.t:
                # The same again and again until something comes from outside.
                turns = (following - start) // took
                if turns > 1:
                    self.cycles.append((start, start + turns * took, took, events))
                    self.t = start + turns * took
                last = said
                continue
            if changed or said != last:
                last, gap, changed_at = said, start - changed_at, start
                restless = 0 if len(self.events) > events else restless + 1
                if restless > 5000 and 1000 <= quantum < 50_000:
                    # Something is counted at every passage: longer ones, or an hour is never seen.
                    restless, quantum = 0, quantum * 4
                continue
            restless = 0
            if following <= self.t:
                continue
            if not self.clock_used:
                self._jump(following)
                continue
            self._leap(kept, said, following, quantum, changed_at, gap)

    def _leap(self, kept, said, limit, quantum, changed_at, gap) -> None:
        """Forward to the first moment at which a passage of loop() does something else."""
        here = self._save()
        low = self.t

        def idle(at: int) -> bool:
            self._restore(here)
            self.t = at
            self.looking = not said
            try:
                changed, now = self._loop(quantum)
            except Different:
                changed, now = True, b""
            self.looking = False
            self._restore(here)
            return not changed and now == said

        high = None
        # What comes back every so often comes back now too.
        if gap > 2000 and changed_at + gap > low and changed_at + gap + 1000 < limit:
            if not idle(changed_at + gap + 1000):
                high = changed_at + gap + 1000
                if changed_at + gap - 1000 > low and idle(changed_at + gap - 1000):
                    low = changed_at + gap - 1000

        # The first moment, of a few in the last seconds before ``at``, at which it does something. With one look
        # every thirty seconds, millis() % 1000 < 500 was always found in its dark half: a light that blinks after
        # ten minutes never lit.
        def busy(low: int, at: int) -> Optional[int]:
            looks = {at - back * 1000 for back in _LOOKS_BACK if at - back * 1000 > low}
            return next((when for when in sorted(looks) if not idle(when)), None)

        step = 1000
        while high is None:
            at = low + step
            if at >= limit:
                high = busy(low, limit - 1) if limit - 1 > low else None
                if high is None:
                    self._jump(limit)
                    return
                break
            high = busy(low, at)
            if high is None:
                low = at
                step = min(step * 2, max(50_000, (low - changed_at) // 20))
        while high - low > SECOND:
            middle = (low + high) // 2
            found = busy(low, middle)
            low, high = (middle, high) if found is None else (low, found)
        while high - low > max(quantum, 1000):
            middle = (low + high) // 2
            if idle(middle):
                low = middle
            else:
                high = middle
        self.t = high

    # -- what is asked of a run

    def value_at(self, pin: int, at: int) -> Any:
        for start, stop, long, _ in self.cycles:
            if start <= at < stop:
                at = start + (at - start) % long
                break
        value = None
        for when, one, new in self.events:
            if when > at:
                break
            if one == pin:
                value = new
        return value

    def changes(self, pin: int) -> tuple[list[tuple[int, Any]], int]:
        """(the changes seen, how many there were with the repeated ones)."""
        mine = [(when, value) for when, one, value in self.events if one == pin]
        more = 0
        for start, stop, long, first in self.cycles:
            turn = [w for w, one, _ in self.events[first:] if one == pin and w < start + long]
            more += len(turn) * ((stop - start) // long - 1)
        return mine, len(mine) + more

    def said(self) -> str:
        return bytes(value for _, value in self.serial).decode("utf-8", "replace")


def _at(steps, t: int) -> Any:
    i = bisect.bisect_right(steps, t, key = lambda step: step[0])
    return steps[i - 1][1] if i else None


def level(value: Any) -> str:
    return (
        "not driven"
        if value is None
        else value
        if isinstance(value, str)
        else "HIGH"
        if value
        else "LOW"
    )


# --- a request: the tests that were written, and the tries nobody has to write ---------------------------


def _board(elf: avr.Elf, chip: str, test: dict) -> Board:
    functions = test.get("functions") or []
    board = Board(
        elf,
        chip,
        {
            int(pin): [tuple(step) for step in steps]
            for pin, steps in (test.get("inputs") or {}).items()
        },
        [{**one, "steps": [tuple(step) for step in one["steps"]]} for one in functions],
        [(at, byte) for at, text in test.get("serial") or [] for byte in text.encode()],
    )
    board.function_steps = [sorted(tuple(s) for s in one["steps"]) for one in functions]
    return board


def _summary(board: Board, most: int = 6) -> dict:
    pins = {}
    for pin in sorted({pin for _, pin, _ in board.events}):
        seen, count = board.changes(pin)
        if all(value is None for _, value in seen):
            continue
        told = [f"{level(value)} at {when / SECOND:.3f} s" for when, value in seen[:most]]
        if count > most:
            told.append(f"… {count} changes in all")
        pins[pin_name(pin, board.analog)] = told
    return pins


# time a program has, once switched on, to put its pins where it wants them (microseconds)
STARTING = 1000


def _judge(board: Board, expect: dict) -> Optional[str]:
    """None if it is as expected, else what was seen."""
    if "serial_has" in expect:
        said = board.said()
        return None if expect["serial_has"] in said else f"it wrote {said[-160:]!r}"
    pin, wanted = expect["pin"], expect["is"]
    if "at" in expect:
        moments = [expect["at"]]
    else:
        start, stop = expect["from"], expect["to"]
        moments = [start, *(w for w, p, _ in board.events if p == pin and start < w <= stop), stop]
    # pinMode() before digitalWrite() drives the pin low for a few microseconds: "from the start" does not mean those
    for at in sorted({max(at, STARTING) for at in moments}):
        value = board.value_at(pin, at)
        found = level(value)
        right = found == wanted or (
            wanted in ("ON", "PWM")
            and isinstance(value, str)
            and (wanted == "ON" or found[:3] == "PWM")
        )
        if not right and wanted == "ON":
            right = found == "HIGH"
        if not right:
            return f"at {at / SECOND:.3f} s it is {found}"
    return None


def _tests(
    elf: avr.Elf, chip: str, tests: list, budget: int
) -> tuple[list, dict[int, set], set[int]]:
    """What each test showed, the levels they saw on each pin, and the pins that moved in one."""
    told, seen, moved = [], {}, set()
    for test in tests:
        board = _board(elf, chip, test)
        run = board.run(test["seconds"], budget // max(1, len(tests)))
        failed = []
        for expect in test["expect"]:
            late = max(expect.get("at", 0), expect.get("to", 0)) / SECOND
            if late > run["simulated_s"] + 0.001:
                found = f"only {run['simulated_s']} s were simulated"
            else:
                found = _judge(board, expect)
            if found:
                failed.append({"expected": expect["told"], "found": found})
            elif "pin" in expect:
                seen.setdefault(expect["pin"], set()).add(expect["is"] != "LOW")
        moved |= {pin for when, pin, _ in board.events if when > SECOND}  # not at power-on
        one = {
            "test": test["name"],
            "passed": not failed and not board.missing and "stuck" not in run,
            **run,
        }
        if failed:
            one["failed"] = failed
        if board.missing:
            one["not_in_the_program"] = [f"no function {name}" for name in board.missing]
        one["outputs"] = _summary(board)
        if said := board.said().strip():
            one["serial"] = said[:600]
        told.append(one)
    return told, seen, moved


def _tries(
    elf: avr.Elf, chip: str, seconds: float, budget: int, functions: list, moved: set[int]
) -> dict:
    """With every input at its ends and in the middle, whatever the program is for: what moves, and what never does."""
    ends: list[list] = []  # what a sensor's function answers in the tests: its least and its most
    for pick in (min, max):
        ends.append(
            [{**one, "steps": [[0, pick(v for _, v in one["steps"])]]} for one in functions]
        )
    if ends[0] == ends[1]:
        del ends[1]
    first = _board(elf, chip, {"functions": ends[0]})
    runs = [("nothing connected", first, first.run(seconds, budget // 8))]
    analog = sorted(first.read_analog)
    digital = sorted(first.read_pins - {-1})
    given: list[dict[int, int]] = []
    for value in (0, 1023, 512):
        for bit in (0, 1):
            given.append({**dict.fromkeys(analog, value), **dict.fromkeys(digital, bit)})
    middle = {**dict.fromkeys(analog, 512), **dict.fromkeys(digital, 1)}
    for pin in analog:
        given += [{**middle, pin: 0}, {**middle, pin: 1023}]
    for pin in digital:
        given.append({**middle, pin: 0})
    given = [dict(one) for one in dict.fromkeys(tuple(sorted(g.items())) for g in given if g)][:16]
    pairs = [(one, end) for end in ends for one in given or [{}]][:20]
    for one, functions in pairs:
        named = ", ".join(
            f"{pin_name(pin, first.analog)}={'LOW HIGH'.split()[v] if pin in digital and pin not in analog else v}"
            for pin, v in one.items()
        )
        for sensor in functions:
            named += f"{', ' if named else ''}{sensor['function']}={sensor['steps'][0][1]}"
        board = _board(
            elf, chip, {"inputs": {p: [[0, v]] for p, v in one.items()}, "functions": functions}
        )
        runs.append((named, board, board.run(seconds, budget // (len(pairs) + 2))))
    if digital:
        # Pressed and let go, one after the other.
        steps = {p: [[0, 1], *([(i + 1) * 5 * SECOND, 0], [(i + 1) * 5 * SECOND + 300_000, 1])]
                 for i, p in enumerate(digital)}  # fmt: skip
        board = _board(
            elf,
            chip,
            {"inputs": {**{p: [[0, 512]] for p in analog}, **steps}, "functions": ends[-1]},
        )
        runs.append(
            (
                "each digital input LOW for 0.3 s, one every 5 s",
                board,
                board.run(seconds, budget // 8),
            )
        )
    return _facts(runs, analog, digital, moved)


def _facts(runs: list, analog: list[int], digital: list[int], moved: set[int]) -> dict:
    """``moved``: the pins that a test saw at work. A lamp that lights after ten minutes stays dark in tries of ten,
    and "never moves: the program does not work" stood beside five tests passed."""
    board = runs[0][1]
    name = lambda pin: pin_name(pin, board.analog)  # noqa: E731
    outputs = sorted({pin for _, b, _ in runs for _, pin, v in b.events if v is not None})
    notes, still = [], []
    for pin in (p for p in outputs if p not in moved):
        levels = {
            level(v) for _, b, _ in runs for _, p, v in b.events if p == pin and v is not None
        }
        settled = {level(b.value_at(pin, b.t)) for _, b, _ in runs}
        if len(levels) == 1:
            still.append(f"{name(pin)} is always {levels.pop()}")
        elif all(b.changes(pin)[1] <= 2 for _, b, _ in runs) and len(settled) == 1:
            still.append(f"{name(pin)} settles {settled.pop()} at the start and never moves again")
    covered = min(run["simulated_s"] for _, _, run in runs)
    if still:
        notes.append(
            f"NEVER MOVES, in {len(runs)} runs of up to {covered} s with the inputs at their ends and in the "
            f"middle: {'; '.join(still)}. If it should, the program does not work: find why"
        )
    stuck = {run["stuck"]: named for named, _, run in runs if "stuck" in run}
    notes += [f"STUCK with {named}: {why}" for why, named in list(stuck.items())[:3]]
    notes += sorted({run["memory"] for _, _, run in runs if "memory" in run})[:1]
    if board.not_pwm:
        notes.append(
            f"analogWrite on {', '.join(map(name, sorted(board.not_pwm)))}, which has no PWM: only on or off"
        )
    behaviour = {named: (_summary(b, 100), b.said()) for named, b, _ in runs}
    if (
        len(analog) + len(digital)
        and len(runs) > 2
        and not moved
        and len(set(map(repr, behaviour.values()))) == 1
    ):
        notes.append("nothing it does depends on its inputs, at any of the values tried")
    told = []
    for named, b, run in runs:
        moves = _summary(b, 3)
        told.append(
            {"inputs": named, "outputs": moves}
            | ({"stuck": run["stuck"]} if "stuck" in run else {})
        )
    return {
        "reads": [name(pin) for pin in (*digital, *analog)],
        "drives": [name(pin) for pin in outputs],
        "seconds": covered,
        "notes": notes,
        "tries": told,
        "i2c": sorted({f"0x{a:02x}" for _, b, _ in runs for a in b.i2c}),
        "floating": [name(pin) for pin in sorted(runs[0][1].floating) if pin in digital],
    }


def answer(request: dict) -> dict:
    elf = avr.Elf(Path(request["elf"]).read_bytes())
    chip = request["chip"]
    if chip not in CHIPS:
        return {"error": f"the {chip} cannot be simulated here: {', '.join(CHIPS)}"}
    found: dict = {}
    vectors = {
        int(name[9:]) for _, _, name in elf.functions if name.startswith("__vector_") and name[9:].isdigit()
    }  # fmt: skip
    if own := sorted(vectors - _CORE_VECTORS[chip]):
        found["not_simulated"] = f"its own interrupt routines ({', '.join(map(str, own))})"
    tests, moved = request.get("tests") or [], set()
    if tests:
        found["tests"], seen, moved = _tests(elf, chip, tests, REQUEST_MOST // 2)
        found["seen"] = {pin_name(p, CHIPS[chip]["analog"]): sorted(v) for p, v in seen.items()}
    sensors: dict[str, dict] = {}
    for test in tests:
        for one in test.get("functions") or []:
            sensors.setdefault(one["function"], {**one, "steps": []})["steps"].extend(one["steps"])
    functions = list(sensors.values())
    found["tries"] = _tries(
        elf, chip, request.get("seconds", 600), REQUEST_MOST // 2, functions, moved
    )
    return found


if __name__ == "__main__":
    print(json.dumps(answer(json.loads(Path(sys.argv[1]).read_text(encoding = "utf-8")))))
