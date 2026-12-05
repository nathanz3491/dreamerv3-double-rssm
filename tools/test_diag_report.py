"""tools/diag_report.py: RESULT lines in, markdown tables out (no JAX)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import diag_report  # noqa: E402


def line(**kw):
  return 'RESULT ' + json.dumps(kw) + '\n'


class DiagReportTest(unittest.TestCase):

  def setUp(self):
    self.dir = tempfile.mkdtemp()
    self.path = os.path.join(self.dir, 'a.log')
    with open(self.path, 'w') as f:
      f.write('noise before\n')
      f.write(line(probe='craft', run='vanilla',
                   wood_pickaxe=dict(trials=4, within1=0.25, within2=0.5,
                                     within3=0.5, within40=1.0, key_in_first3=0.5),
                   stone_pickaxe=dict(trials=4, within1=0.0, within2=0.0,
                                      within3=0.0, within40=0.0, key_in_first3=0.0)))
      f.write(line(probe='memory', run='honest_map_fix', worlds=2,
                   same_final_view=1.0, placed_ok=1.0,
                   out=dict(trials=4, toward=0.75, toward_n=4, toward_se=0.25,
                            disp20=1.5, disp20_se=0.5, reached=0.5, crafted=0.25),
                   **{'in': dict(trials=4, toward=1.0, toward_n=4, toward_se=0.0,
                                 disp20=2.0, disp20_se=None, reached=1.0,
                                 crafted=0.5)}))

  def render(self):
    sys.argv = ['diag_report.py', self.path]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      diag_report.main()
    return buf.getvalue()

  def test_load_keeps_last_result_per_probe_and_run(self):
    res = diag_report.load([self.path])
    self.assertEqual(sorted(res), ['craft', 'memory'])
    self.assertEqual(res['craft']['vanilla']['wood_pickaxe']['within3'], 0.5)

  def test_tables(self):
    text = self.render()
    self.assertIn('| vanilla | wood_pickaxe | first frame | 4 | 25% | 50% | 100% | 50% |',
                  text)
    self.assertIn('| honest_map_fix | out of view | 4 | 75% ± 25% | 1.50 ± 0.50 | 50% | 25% |',
                  text)
    self.assertIn('same final view across the pair: honest_map_fix 100%', text)

  def test_missing_values_print_a_dash(self):
    self.assertEqual(diag_report.pct(None), '-')
    self.assertEqual(diag_report.pm(None, 0.1), '-')
    self.assertEqual(diag_report.pm(0.5, None), '50%')


if __name__ == '__main__':
  unittest.main()
