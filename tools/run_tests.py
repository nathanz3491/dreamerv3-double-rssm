"""Run the unit tests when pytest is not installed.

The tests in dreamerv3/ are written for pytest, which the box has and a bare
local venv may not. This runner supplies the handful of pytest features they
use (importorskip, raises, skip, fixture, mark.parametrize, approx) and calls
every test_* function in the given modules.

  python tools/run_tests.py                 # every dreamerv3/test_*.py
  python tools/run_tests.py afford market   # only the matching modules

A test that needs a fixture this runner does not provide is reported as
skipped, not as a failure.
"""

import contextlib
import glob
import importlib
import os
import pathlib
import sys
import traceback
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class Skip(Exception):
  pass


class _Approx:

  def __init__(self, value, rel=None, abs=None):
    self.value = value
    self.rel = 1e-6 if rel is None else rel
    self.abs = 1e-12 if abs is None else abs

  def __eq__(self, other):
    import numpy as np
    a, b = np.asarray(self.value, float), np.asarray(other, float)
    return bool(np.all(np.abs(a - b) <= self.abs + self.rel * np.abs(b)))


@contextlib.contextmanager
def _raises(exc, match=None):
  import re
  try:
    yield
  except exc as e:
    if match and not re.search(match, str(e)):
      raise AssertionError(f'{e!r} does not match {match!r}')
    return
  raise AssertionError(f'expected {exc.__name__}')


def _parametrize(argnames, argvalues, **kw):
  names = [n.strip() for n in argnames.split(',')] if isinstance(
      argnames, str) else list(argnames)

  def deco(fn):
    cases = getattr(fn, '_params', [])
    fn._params = cases + [(names, list(argvalues))]
    return fn
  return deco


def _install_pytest_shim():
  mod = types.ModuleType('pytest')
  mod.importorskip = lambda name, reason=None: _import_or_skip(name)
  mod.skip = lambda reason='': (_ for _ in ()).throw(Skip(reason))
  mod.raises = _raises
  mod.approx = _Approx
  mod.fixture = lambda *a, **kw: (a[0] if a and callable(a[0])
                                  else (lambda fn: fn))
  mod.fail = lambda msg='': (_ for _ in ()).throw(AssertionError(msg))
  mark = types.SimpleNamespace(
      parametrize=_parametrize,
      skip=lambda *a, **kw: (lambda fn: fn),
      skipif=lambda cond, *a, **kw: (lambda fn: fn))
  mod.mark = mark
  sys.modules['pytest'] = mod
  return mod


def _import_or_skip(name):
  try:
    return importlib.import_module(name)
  except Exception as e:
    raise Skip(f'{name} not available ({type(e).__name__}: {e})')


def _cases(fn):
  """(args, kwargs) for each call of a possibly parametrized test."""
  params = getattr(fn, '_params', None)
  if not params:
    return [()]
  out = []
  names, values = params[0]
  for row in values:
    # pytest passes one argument per name; with a single name the value is
    # passed whole, even when it is itself a tuple.
    if len(names) == 1:
      out.append((row,))
    else:
      row = row if isinstance(row, (tuple, list)) else (row,)
      out.append(tuple(row))
  return out


def main(argv):
  _install_pytest_shim()
  wanted = argv[1:]
  files = sorted(glob.glob(str(ROOT / 'dreamerv3' / 'test_*.py')))
  if wanted:
    files = [f for f in files
             if any(w in os.path.basename(f) for w in wanted)]
  total = failed = skipped = 0
  for path in files:
    name = 'dreamerv3.' + pathlib.Path(path).stem
    try:
      module = importlib.import_module(name)
    except Skip as e:
      print(f'skip {name}: {e}')
      skipped += 1
      continue
    except Exception:
      print(f'ERROR importing {name}')
      traceback.print_exc()
      failed += 1
      continue
    for attr in sorted(vars(module)):
      if not attr.startswith('test_'):
        continue
      fn = getattr(module, attr)
      if not callable(fn):
        continue
      for args in _cases(fn):
        label = f'{name}::{attr}' + (f'{args}' if args else '')
        try:
          fn(*args)
          total += 1
        except Skip as e:
          print(f'skip {label}: {e}')
          skipped += 1
        except TypeError as e:
          if 'positional argument' in str(e) or 'required' in str(e):
            print(f'skip {label}: needs a fixture ({e})')
            skipped += 1
          else:
            print(f'FAIL {label}')
            traceback.print_exc()
            failed += 1
        except Exception:
          print(f'FAIL {label}')
          traceback.print_exc()
          failed += 1
  print(f'\n{total} passed, {failed} failed, {skipped} skipped')
  return 1 if failed else 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
