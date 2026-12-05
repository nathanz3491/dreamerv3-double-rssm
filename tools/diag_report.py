"""Tabulate the RESULT lines of tools/diag_probes.py logs as markdown.

  python tools/diag_report.py ~/logdir/diag/*.log
"""

import json
import sys


def load(paths):
  out = {}
  for p in paths:
    for line in open(p, errors='replace'):
      if line.startswith('RESULT '):
        r = json.loads(line[7:])
        key = r['run']
        if 'delay' in r:
          key += f' (+{r["delay"]} steps)'
        out.setdefault(r['probe'], {})[key] = r
  return out


def pct(x):
  return '-' if x is None else f'{100 * x:.0f}%'


def num(x, nd=2):
  return '-' if x is None else f'{x:.{nd}f}'


def pm(x, s, f=pct):
  if x is None:
    return '-'
  return f(x) if s is None else f'{f(x)} ± {f(s)}'


def table(head, rows):
  lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
  lines += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
  return '\n'.join(lines)


def main():
  res = load(sys.argv[1:])
  if 'craft' in res:
    rows = []
    for run, r in res['craft'].items():
      for kind in ('wood_pickaxe', 'stone_pickaxe', 'mid_wood_pickaxe',
                   'mid_stone_pickaxe'):
        if kind not in r:
          continue
        k = r[kind]
        rig = 'mid-episode' if kind.startswith('mid_') else 'first frame'
        rows.append([run, kind.replace('mid_', ''), rig, k['trials'],
                     pct(k['within1']), pct(k['within3']), pct(k['within40']),
                     pct(k['key_in_first3'])])
    print('### Rigged crafting\n')
    print(table(['run', 'item', 'rig', 'trials', '≤1 step', '≤3 steps',
                 '≤40 steps', 'craft key in first 3'], rows) + '\n')
  if 'audit' in res:
    rows = []
    for run, r in res['audit'].items():
      k = r['kinds']
      rows.append([run, r['steps'], pct(r['wasted']), pct(k.get('noop')),
                   pct(k.get('move_blocked')), pct(k.get('do_nothing')),
                   pct(k.get('special_failed')), pct(k.get('special_failed_dead')),
                   ', '.join(f'{n} {100 * v:.0f}%' for n, v in r['top_failed'][:3])])
    print('### Steps that changed nothing\n')
    print(table(['run', 'steps', 'all wasted', 'NOOP', 'blocked move',
                 'DO on nothing', 'failed craft/place', 'impossible action',
                 'top failed'], rows) + '\n')
  if 'memory' in res:
    rows = []
    for run, r in res['memory'].items():
      # Prefer the pairs whose final observations are identical.
      for cond in ('out', 'in'):
        c = r.get(cond + '_clean') or r[cond]
        rows.append([run, 'out of view' if cond == 'out' else 'in view',
                     c['trials'], pm(c['toward'], c['toward_se']),
                     pm(c['disp20'], c['disp20_se'], num),
                     pct(c['reached']), pct(c['crafted'])])
    print('### Out-of-view memory (chance = 50% toward)\n')
    print(table(['run', 'table', 'trials', 'first move toward table',
                 'tiles toward it at step 20', 'reached table', 'crafted'], rows))
    print('\nsame final view across the pair: ' + ', '.join(
        f'{run} {pct(r["same_final_view"])}' for run, r in res['memory'].items()) + '\n')
  if 'gap' in res:
    rows = []
    for run, r in res['gap'].items():
      rows.append([run, r['decisions'], pct(r['pick_none']),
                   pm(r['pick_success'], r['pick_success_se']),
                   pct(r['expected_under_manager']), pct(r['uniform_goal']),
                   pct(r['best_goal']), pm(r['future_success'], r['future_success_se']),
                   pct(r['future_found'])])
    print('### Manager vs worker (goal reached within one hold)\n')
    print(table(['run', 'decisions', 'picked NONE', "manager's pick",
                 'manager-weighted', 'any open goal (mean)', 'best open goal',
                 'goal actually reached next', 'next goal found'], rows) + '\n')
    for run, r in res['gap'].items():
      print(f'{run} per-goal success: ' + ', '.join(
          f'{g} {pct(v["success"])} (n={v["n"]})' for g, v in r['per_goal'].items()))
      print(f'{run} picks: ' + ', '.join(f'{g} {n}' for g, n in r['picks'].items()))


if __name__ == '__main__':
  main()
