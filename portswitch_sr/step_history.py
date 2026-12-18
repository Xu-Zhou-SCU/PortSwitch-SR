"""Per-instance histories for a deterministic exported step(inputs) function.

Reset at the initial solution. Call trial() as often as needed before solving
the next accepted step. Use commit() once with the completed measurements,
or rollback() to discard the last trial. Serialize calls to each instance.
A new successful trial supersedes any previous ticket for the same step.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import math
import operator
import re


MAX_LAG = 4096


@dataclass(frozen=True, eq=False)
class Trial:
    """An opaque single-use ticket. Only the producing instance accepts it."""

    index: int
    states: tuple[int, ...]


def _index(value):
    if isinstance(value, bool):
        raise ValueError("Expected a nonnegative integer step index")
    try:
        n = operator.index(value)
    except TypeError as exc:
        raise ValueError("Expected a nonnegative integer step index") from exc
    if n < 0:
        raise ValueError("Expected a nonnegative integer step index")
    return n


def _vector(values, names):
    """Named recordings are checked exactly. Sequences follow the exposed order."""
    if isinstance(values, Mapping):
        if values.keys() != set(names):
            raise ValueError(f"Expected exactly {names}")
        values = tuple(values[key] for key in names)
    if isinstance(values, (str, bytes)):
        raise ValueError("Expected a vector of finite values")
    try:
        result = tuple(map(float, values))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Expected a vector of finite values") from exc
    if len(result) != len(names) or not all(map(math.isfinite, result)):
        raise ValueError(f"Expected {len(names)} finite values")
    return result


class StepHistory:
    """Wrap one pure predictor. Gates, signals and states accept mappings or sequences.

    Pass model['inputs'], model['channels'] and the generated model.py step.
    A sequence of gates follows gate_names, measurements follow signal_names,
    and states follow channels. Time indices count accepted physical steps.
    Each declared lag must be at most MAX_LAG accepted steps.
    """

    def __init__(self, inputs, channels, step):
        self.inputs = tuple(inputs)
        self.channels = tuple(channels)
        n = len(self.channels)
        if not callable(step) or not n or self.channels != tuple(f"S{j+1}" for j in range(n)):
            raise ValueError("Supply an ordered S1..Sn schema and a callable step")
        if (not self.inputs or not all(isinstance(k, str) for k in self.inputs)
                or len(set(self.inputs)) != len(self.inputs)):
            raise ValueError("Expected distinct named inputs")
        gates = tuple(k for k in self.inputs if re.fullmatch(r"G[1-9]\d*", k))
        if not gates or any(int(k[1:]) > n for k in gates):
            raise ValueError("Gates must correspond to known output channels")
        self.gate_names = gates
        self._gate_at = tuple(gates.index(f"G{j+1}") if f"G{j+1}" in gates else -1 for j in range(n))
        states = tuple(f"s{j+1}" for j in range(n))
        self._drop = "vfvd" in self.inputs
        current = gates + (("vfvd",) if self._drop else ())
        signals, fields = [], []
        for key in self.inputs:
            if key in current:
                fields.append((0, key))
                continue
            m = re.fullmatch(r"([A-Za-z][A-Za-z0-9_]*)_prev([2-9]|[1-9]\d+)?", key)
            if not m:
                raise ValueError(f"Unknown input {key}")
            name = m[1]
            if re.fullmatch(r"[Gs]\d+", name):
                if name not in gates and name not in states:
                    raise ValueError(f"Unknown gate or state {key}")
            elif name not in signals:
                signals.append(name)
            lag = m[2] or "1"
            if len(lag) > len(str(MAX_LAG)) or int(lag) > MAX_LAG:
                raise ValueError(f"History depth exceeds {MAX_LAG} accepted steps")
            fields.append((int(lag), name))
        self.signal_names = tuple(signals)
        stored = gates + self.signal_names + states
        self._layout = tuple((lag, (stored if lag else current).index(k)) for lag, k in fields)
        self._depth = max(1, max(lag for lag, _ in fields))
        self._step = step
        self._frames = ()
        self._index = None
        self._pending = None

    @property
    def index(self):
        """Most recently committed step, or None before reset."""
        return self._index

    def _gates(self, values):
        values = _vector(values, self.gate_names)
        if not all(x in (0., 1.) for x in values):
            raise ValueError("Expected binary gates")
        return values

    def _states(self, values, gates):
        values = _vector(values, self.channels)
        for s, k in zip(values, self._gate_at):
            if s not in (0., 1., 2.) or (s == 2. and (k == -1 or gates[k] != 1.)):
                raise ValueError("Invalid state or IGBT conduction without a gate")
        return tuple(map(int, values))

    def reset(self, gates, signals, states, *, index=0):
        """Initialize every lag from one completed solution. Invalidate all tickets."""
        index = _index(index)
        g = self._gates(gates)
        frame = g + _vector(signals, self.signal_names) + self._states(states, g)
        self._frames = (frame,) * self._depth
        self._index = index
        self._pending = None

    def trial(self, index, gates, *, vfvd=None):
        """Evaluate at the next step without advancing any accepted sample."""
        index = _index(index)
        if self._index is None or index != self._index + 1:
            raise ValueError("Reset first and evaluate the next uncommitted step")
        self._pending = None
        g = self._gates(gates)
        now = g
        if self._drop:
            drop = _vector((vfvd,), ("vfvd",))[0]
            if drop < 0:
                raise ValueError("Forward drop must be nonnegative")
            now = g + (drop,)
        elif vfvd is not None:
            raise ValueError("This model has no forward-drop input")
        frames = (now,) + self._frames
        row = tuple(frames[lag][j] for lag, j in self._layout)
        ticket = Trial(index, self._states(self._step(row), g))
        self._pending = (ticket, g)
        return ticket

    def _check(self, ticket):
        if self._pending is None or ticket is not self._pending[0]:
            raise ValueError("Stale, discarded or foreign trial")
        return self._pending[1]

    def rollback(self, ticket):
        """Discard the trial. An already committed step cannot be rolled back."""
        self._check(ticket)
        self._pending = None

    def commit(self, ticket, signals, *, observed_states=None):
        """Accept once. Supply observed_states only for teacher-forced replay."""
        gates = self._check(ticket)
        values = _vector(signals, self.signal_names)
        states = ticket.states if observed_states is None else self._states(observed_states, gates)
        frame = gates + values + states
        self._frames = (frame,) + self._frames[:-1]
        self._index = ticket.index
        self._pending = None
