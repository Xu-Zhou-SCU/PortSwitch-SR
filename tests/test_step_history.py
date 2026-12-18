"""Deterministic solver-callback tests. No data, compilers or native solvers needed."""
from dataclasses import FrozenInstanceError
import math
import unittest

try:
    from portswitch_sr.step_history import StepHistory, Trial
except ModuleNotFoundError as exc:
    if exc.name not in ("portswitch_sr", "portswitch_sr.step_history"):
        raise
    from step_history import StepHistory, Trial


INPUTS = ("io_prev2", "G1", "vce1_prev", "G1_prev", "io_prev", "s1_prev",
          "s2_prev", "vfvd", "io_prev3")
CHANNELS = ("S1", "S2")


def instance():
    rows = []

    def step(x):
        rows.append(x)
        return [2 if x[1] else 0, int(math.copysign(1., x[4]) < 0.)]

    model = StepHistory(INPUTS, CHANNELS, step)
    model.reset([0], [4., 5.], [1, 0])
    return model, rows


class TestStepHistory(unittest.TestCase):
    def test_repeat_reject_retry_and_history(self):
        model, rows = instance()
        self.assertEqual(model.signal_names, ("io", "vce1"))
        old = model.trial(1, [1], vfvd=.1)
        second = model.trial(1, [1], vfvd=.1)
        self.assertEqual(rows, [(4., 1., 5., 0., 4., 1, 0, .1, 4.)]*2)
        self.assertEqual(old.states, second.states)
        self.assertIsNot(old, second)
        with self.assertRaises(ValueError):
            model.commit(old, [7., 8.])
        model.rollback(second)
        with self.assertRaises(ValueError):
            model.commit(second, [7., 8.])
        self.assertEqual(model.index, 0)
        accepted = model.trial(1, [0], vfvd=.2)
        self.assertEqual(accepted.states, (0, 0))
        model.commit(accepted, [7., 8.])
        with self.assertRaises(ValueError):
            model.commit(accepted, [7., 8.])
        candidate = model.trial(2, [1], vfvd=.3)
        self.assertEqual(rows[-1], (4., 1., 8., 0., 7., 0, 0, .3, 4.))
        model.commit(candidate, [9., 10.])
        candidate = model.trial(3, [0], vfvd=0.)
        self.assertEqual(rows[-1], (7., 0., 10., 1., 9., 2, 0, 0., 4.))
        model.commit(candidate, [11., 12.])
        model.trial(4, [1], vfvd=0.)
        self.assertEqual(rows[-1], (9., 1., 12., 0., 11., 0, 0, 0., 7.))

    def test_foreign_forged_and_pre_reset_tickets(self):
        a, left = instance()
        b, right = instance()
        x = a.trial(1, [1], vfvd=.01)
        y = b.trial(1, [1], vfvd=.01)
        with self.assertRaises(FrozenInstanceError):
            x.index = 4
        for invalid in (x, None, Trial(y.index, y.states)):
            with self.assertRaises(ValueError):
                b.commit(invalid, [3., 2.])
            with self.assertRaises(ValueError):
                b.rollback(invalid)
        a.reset([0], [10., 20.], [0, 0])
        with self.assertRaises(ValueError):
            a.commit(x, [3., 2.])
        b.commit(y, [30., 40.])
        a.trial(1, [1], vfvd=0.)
        b.trial(2, [0], vfvd=.1)
        self.assertEqual(left[-1][4], 10.)
        self.assertEqual(right[-1][4], 30.)
        self.assertEqual((a.index, b.index), (0, 1))

    def test_mapping_copy_signed_zero_and_feedback(self):
        model, rows = instance()
        recording = {"vce1": 1., "io": -0.}
        model.reset({"G1": 1}, recording, {"S2": 0, "S1": 2}, index=15)
        recording["io"] = 99.
        ticket = model.trial(16, {"G1": 0}, vfvd=0.)
        self.assertEqual(ticket.states, (0, 1))
        self.assertEqual(math.copysign(1., rows[-1][4]), -1.)
        model.commit(ticket, recording)
        recording["io"] = 100.
        second = model.trial(17, [1], vfvd=0.)
        self.assertEqual(rows[-1][4:7], (99., 0, 1))
        model.commit(second, [0., 2.], observed_states={"S1": 1, "S2": 1})
        model.trial(18, [1], vfvd=0.)
        self.assertEqual(rows[-1][5:7], (1, 1))

    def test_invalid_commit_is_atomic(self):
        model, rows = instance()
        t = model.trial(1, [0], vfvd=0.)
        for bad in (None, [math.inf, 0], [1.], [math.nan, 0.], {"vce1": 3., "other": 1.}):
            with self.assertRaises(ValueError):
                model.commit(t, bad)
        for invalid in ([2, 1], [1, 2], [1., .5], [1., -1.]):
            with self.assertRaises(ValueError):
                model.commit(t, [1., 2.], observed_states=invalid)
        self.assertEqual(model.index, 0)
        model.commit(t, [3., 6.])
        model.trial(2, [1], vfvd=0.)
        self.assertEqual(rows[-1][:5], (4., 1., 6., 0., 3.))

    def test_bad_trials_do_not_advance_history(self):
        model, rows = instance()
        for index in (0, 2, -1, 1., True, None):
            with self.assertRaises(ValueError):
                model.trial(index, [1], vfvd=0.)
        for drop in (-1., math.nan, math.inf, None):
            with self.assertRaises(ValueError):
                model.trial(1, [1], vfvd=drop)
        for gates in ([], [.5], [2], {"G2": 0}, [1, 1]):
            with self.assertRaises(ValueError):
                model.trial(1, gates, vfvd=0.)
        self.assertEqual((model.index, rows), (0, []))

    def test_callback_failure_and_ungated_diode(self):
        replies = iter(([1, 0], [0, 2], [2, 0], [0], None, [0, 1]))
        m = StepHistory(("G1", "s1_prev"), CHANNELS, lambda x: next(replies))
        with self.assertRaises(ValueError):
            m.trial(1, [0])
        m.reset([0], [], [0, 0])
        first = m.trial(1, [0])
        for _ in range(4):
            with self.assertRaises(ValueError):
                m.trial(1, [0])
        with self.assertRaises(ValueError):
            m.commit(first, [])
        self.assertEqual(m.index, 0)
        ticket = m.trial(1, [0])
        self.assertEqual(ticket.states, (0, 1))
        m.commit(ticket, [])
        self.assertEqual(m.index, 1)

    def test_history_depth_limit(self):
        model = StepHistory(("G1", "io_prev4096"), ("S1",), lambda x: [int(x[1] > 0)])
        model.reset([0], [1.], [1])
        ticket = model.trial(1, [0])
        self.assertEqual(ticket.states, (1,))
        model.commit(ticket, [-1.])
        self.assertEqual(model.trial(2, [0]).states, (1,))
        for lag in ("4097", "999999999", "9"*5000):
            with self.assertRaisesRegex(ValueError, "History depth exceeds"):
                StepHistory(("G1", "io_prev"+lag), ("S1",), lambda x: [0])

    def test_bad_schema(self):
        for names in ((), ("G1", "G1"), ("G1", "G2_prev"), ("G1", "s3_prev"),
                      ("G3",), ("G1", "io"), ("G1", "x_prev1"), ("x_prev",)):
            with self.assertRaises(ValueError):
                StepHistory(names, CHANNELS, lambda x: [0, 1])
        with self.assertRaises(ValueError):
            StepHistory(INPUTS, ("S2", "S1"), lambda x: [1, 0])


if __name__ == "__main__":
    unittest.main()
