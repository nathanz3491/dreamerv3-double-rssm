"""Unit tests for telemon. Pure python, no ssh: the remote script is exec'd locally
against a fixture log directory, and the formatters get hand-made data.

  python -m unittest          (from this folder)
"""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from unittest import mock

import telemon


def load_remote(logdir):
    """exec the box script with TELEMON_LOGDIR pointing at a fixture directory."""
    with mock.patch.dict(os.environ, {'TELEMON_LOGDIR': logdir}):
        ns = {'__name__': 'remote_under_test'}
        exec(compile(telemon.REMOTE, '<remote>', 'exec'), ns)
    return ns


def episode(step, score, length):
    return json.dumps({'step': step, 'episode/score': score, 'episode/length': length})


class Fixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.log = self._tmp.name
        self.R = load_remote(self.log)

    def write(self, rel, text):
        path = os.path.join(self.log, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        return path

    def make_run(self, name, lines, steps=1100000.0, tail=''):
        self.write(name + '/metrics.jsonl', '\n'.join(lines) + '\n' + tail)
        self.write(name + '/config.yaml', 'agent:\n  steps: 5\nrun:\n  envs: 1\n  steps: %s\n  x: 1\nscript: train\n' % steps)


class RemoteMetrics(Fixture):
    def test_scan_bins_and_half_written_line(self):
        lines = [episode(100, 1.0, 100), episode(49000, 3.0, 200),
                 json.dumps({'step': 50000, 'fps/train': 9000.0}),
                 episode(51000, 5.0, 300), episode(99000, 7.0, 500)]
        self.make_run('r', lines, tail='{"step": 100100, "episode/sco')
        bins, tail, total = self.R['scan'](os.path.join(self.log, 'r', 'metrics.jsonl'), 50000)
        self.assertEqual(total, 4)
        self.assertEqual(bins[0], [2, 4.0, 2, 300.0])
        self.assertEqual(bins[1], [2, 12.0, 2, 800.0])
        self.assertEqual([t[0] for t in tail], [100, 49000, 51000, 99000])

    def test_tail_window_keeps_last_100k_only(self):
        lines = [episode(s, float(s // 10000), 100) for s in range(10000, 400001, 10000)]
        self.make_run('r', lines)
        _, tail, _ = self.R['scan'](os.path.join(self.log, 'r', 'metrics.jsonl'), 50000)
        self.assertEqual(min(t[0] for t in tail), 310000)

    def test_last_step_ignores_truncated_line(self):
        self.make_run('r', [episode(1000, 1, 1), episode(2000, 1, 1)], tail='{"step": 3')
        self.assertEqual(self.R['last_step'](os.path.join(self.log, 'r', 'metrics.jsonl')), 2000)

    def test_target_steps_reads_run_block(self):
        self.make_run('r', [episode(1, 1, 1)], steps='1100000.0')
        self.assertEqual(self.R['target_steps'](os.path.join(self.log, 'r', 'config.yaml')), 1100000)
        self.assertIsNone(self.R['target_steps'](os.path.join(self.log, 'nope', 'config.yaml')))

    def test_returns_missing_run_is_not_an_error(self):
        self.make_run('abl', [episode(10, 2.0, 50)])
        out = self.R['cmd_returns'](dict(runs=['tele_L3', 'abl'], bin=50000))
        self.assertFalse(out['runs']['tele_L3']['dir'])
        self.assertNotIn('bins', out['runs']['tele_L3'])
        self.assertEqual(out['runs']['abl']['episodes'], 1)
        self.assertEqual(out['runs']['abl']['tail_score'], 2.0)

    def test_dir_without_metrics(self):
        os.makedirs(os.path.join(self.log, 'tele_L3'))
        out = self.R['cmd_returns'](dict(runs=['tele_L3'], bin=50000))
        self.assertTrue(out['runs']['tele_L3']['dir'])
        self.assertFalse(out['runs']['tele_L3']['metrics'])


class RemoteQueueAndScores(Fixture):
    def test_events_summary(self):
        self.write('tele_status.txt',
                   '2026-12-05T10:00:00 tele_L3 queued\n'
                   '2026-12-05T10:05:00 tele_L3 smoke ok\n'
                   '2026-12-05T10:06:00 tele_L3 start pid 1\n'
                   'garbage line\n'
                   '2026-12-05T11:00:00 tele_L3 retry 2\n'
                   '2026-12-05T12:00:00 tele_L4 queued\n')
        ev = self.R['read_events']()
        self.assertEqual(ev['order'], ['tele_L3', 'tele_L4'])
        r = ev['runs']['tele_L3']
        self.assertEqual((r['n'], r['last']['event'], r['start']['event']), (4, 'retry', 'retry'))
        self.assertEqual(ev['runs']['tele_L4']['last']['event'], 'queued')

    def test_no_status_file(self):
        self.assertFalse(self.R['read_events']()['exists'])

    EVAL = ('  ep   1/3  world aa11  100 steps  death    4 ach  hp 0  food 1 drink 1 energy 1\n'
            '  ep   2/3  world bb22  100 steps  death    6 ach  hp 0  food 1 drink 1 energy 1\n'
            '  ep   3/3  world cc33  100 steps  death    5 ach  hp 0  food 1 drink 1 energy 1\n'
            '\n=== 3 episodes, TRAINING policy from /x/logdir/r ===\n'
            'worlds     seeds 30..32   hash 123\n'
            'lifespan   mean  250.0   median  250.0   min 1   max 2\n'
            'achieve    final 5.00   per-step mean 3.00\n')

    def test_parse_eval_log(self):
        p = self.R['parse_eval_log'](self.EVAL)
        self.assertEqual(p['ach'], [4, 6, 5])
        self.assertEqual(p['seeds'], [30, 32])
        self.assertEqual(p['life'], 250.0)
        self.assertTrue(p['done'])
        partial = self.R['parse_eval_log'](self.EVAL.split('\n\n===')[0].rsplit('\n', 2)[0] + '\n')
        self.assertFalse(partial['done'])
        self.assertIsNone(self.R['parse_eval_log']('nothing here'))

    def test_scores_from_rescore_and_archive(self):
        self.make_run('r', [episode(1000, 1, 1)])
        self.write('rescore/r.log', self.EVAL)
        self.write('archived_runs.txt',
                   'Archived runs\n\n== old   last step 1099930\n'
                   '   score w0-29: 5.97 (life 269.4)   w30-59: None\n'
                   '== old2   last step 1099000\n'
                   '   score w0-29: 8.27 (life 274.5)   w30-59: 9.17 (life 311.0)\n'
                   '== never   last step None\n   score w0-29: None   w30-59: None\n')
        os.makedirs(os.path.join(self.log, 'old'))
        out = self.R['cmd_scores'](dict(runs=['r', 'old', 'old2', 'never', 'tele_L3']))['runs']
        self.assertEqual(out['r']['halves']['w0']['ach'], [4, 6, 5])
        self.assertEqual(out['old']['archive']['w0']['mean'], 5.97)
        self.assertNotIn('w30', out['old']['archive'])
        self.assertEqual(out['old2']['archive']['w30']['life'], 311.0)
        self.assertFalse(out['tele_L3']['dir'])

    def test_log_strips_ansi_and_carriage_returns(self):
        self.write('r.log', 'a\n\x1b[31mred\x1b[0m\rprogress 1\rprogress 2\nlast\n')
        out = self.R['cmd_log'](dict(run='r', n=3))
        self.assertEqual(out['lines'], ['progress 1', 'progress 2', 'last'])
        self.assertIsNone(self.R['cmd_log'](dict(run='missing', n=3))['path'])

    def test_training_procs(self):
        rows = [dict(pid=1, user='u', age=5,
                     args='/envs/dv3/bin/python -u dreamerv3/main.py --configs craftax --logdir /home/x/logdir/tele_L3 --a b'),
                dict(pid=2, user='u', age=5, args='tail -f dreamerv3/main.py.log'),
                dict(pid=3, user='v', age=9, args='python dreamerv3/main.py --logdir=/home/x/logdir/other/')]
        got = self.R['training_procs'](rows)
        self.assertEqual([p['run'] for p in got], ['tele_L3', 'other'])

    def test_wrapper_processes_are_not_trainers(self):
        rows = [dict(pid=1, user='u', age=5,
                     args='timeout 3h /envs/dv3/bin/python -u dreamerv3/main.py --logdir /l/s_new_nocb'),
                dict(pid=2, user='u', age=5, args='/envs/dv3/bin/python3.10 -u dreamerv3/main.py --logdir /l/s_new_nocb'),
                dict(pid=3, user='u', age=5, args='bash -c python dreamerv3/main.py --logdir /l/x')]
        self.assertEqual([p['pid'] for p in self.R['training_procs'](rows)], [2])


class LocalFormatting(unittest.TestCase):
    def test_mean_se(self):
        m, se = telemon.mean_se([4, 6, 5])
        self.assertAlmostEqual(m, 5.0)
        self.assertAlmostEqual(se, 1 / 3 ** 0.5)
        self.assertIsNone(telemon.mean_se([3])[1])

    def test_rates(self):
        now = 10000.0
        samples = [[now - 3000, 0], [now - 1500, 1500], [now - 600, 2100]]
        rate, span = telemon.rate_from_samples(samples, now, 3000)
        self.assertEqual(span, 1500)           # oldest sample inside the 30 min window
        self.assertAlmostEqual(rate, 1.0)
        self.assertIsNone(telemon.rate_from_samples([[now - 10, 5]], now, 50))
        self.assertAlmostEqual(telemon.avg_rate(3600, now - 3600, now), 1.0)
        self.assertIsNone(telemon.avg_rate(None, now - 100, now))

    def test_record_sample_resets_on_step_regress(self):
        s = {}
        telemon.record_sample(s, 'r', 100.0, 500)
        telemon.record_sample(s, 'r', 200.0, 900)
        telemon.record_sample(s, 'r', 300.0, 100)
        self.assertEqual(s['r'], [[300.0, 100]])

    def test_fmt(self):
        self.assertEqual(telemon.fmt_dur(59), '59s')
        self.assertEqual(telemon.fmt_dur(3700), '1h 01m')
        self.assertEqual(telemon.fmt_dur(90000), '1d 01h')
        self.assertEqual(telemon.fmt_int(1234567), '1,234,567')
        self.assertEqual(telemon.klabel(50000), '50k')

    def test_table_aligns(self):
        t = telemon.table(['a', 'bb'], [['x', '1'], ['yyy', '22']], left=(0,)).splitlines()
        self.assertEqual(len(t), 4)
        self.assertTrue(t[2].startswith('x  '))
        self.assertTrue(t[3].endswith('22'))

    def test_run_name_validation(self):
        self.assertEqual(telemon.run_name('tele_L3'), 'tele_L3')
        for bad in ('a/b', '../x', 'a b', ''):
            with self.assertRaises(Exception):
                telemon.run_name(bad)

    def item(self, bins, last, **kw):
        d = dict(dir=True, metrics=True, bins=bins, last=last, episodes=sum(b[0] for b in bins.values()),
                 tail_score=2.5, tail_len=111.0)
        d.update(kw)
        return d

    def test_render_returns_side_by_side(self):
        d = dict(runs={
            'tele_L3': self.item({'0': [2, 4.0, 2, 200.0], '1': [1, 5.0, 1, 100.0]}, 60000),
            'abl_plain': self.item({'0': [1, 1.0, 1, 50.0], '1': [1, 3.0, 1, 70.0], '2': [1, 9.0, 1, 10.0]}, 1099962),
            'tele_L4': dict(dir=False)})
        text = telemon.render_returns(d, ['tele_L3', 'tele_L4'], ['abl_plain', 'ghost'], 50000)
        self.assertIn('abl_plain*', text)
        self.assertIn('tele_L4  not started', text)
        self.assertIn('ghost  not on the box', text)
        self.assertIn('Returns heatmap', text)
        self.assertIn('Length heatmap', text)
        self.assertIn('per 50k steps', text)
        self.assertIn('5.00~', text)            # tele_L3 is only at step 60000: bin still filling
        self.assertIn('ref last 2.50', text)    # reference rows are marked in the subtitle
        self.assertIn('Scale', text)
        self.assertIn('low', text)

    def test_render_returns_nothing_started(self):
        d = dict(runs={'tele_L3': dict(dir=False)})
        text = telemon.render_returns(d, ['tele_L3'], [], 50000)
        self.assertIn('tele_L3  not started', text)

    def test_scores_name_the_650k_reads(self):
        self.assertEqual(telemon.READ_RUNS, ['tele_L2_gated_650k', 'tele_L3_gated_650k'])
        d = dict(runs={'tele_L2_gated_650k': dict(dir=False), 'tele_L2_gated': dict(dir=False)})
        text = telemon.render_scores(d, ['tele_L2_gated', 'tele_L2_gated_650k'])
        self.assertIn('tele_L2_gated: not started', text)
        self.assertIn('tele_L2_gated_650k: copied when tele_L2_gated passes 650k', text)

    def test_score_rows_combines_halves(self):
        h0 = dict(ach=[4, 6], planned=2, life=250.0, seeds=[0, 1], done=True, mtime=500.0, src='x')
        h30 = dict(ach=[5, 5], planned=2, life=270.0, seeds=[30, 31], done=True, mtime=600.0, src='y')
        item = dict(run='r', halves=dict(w0=h0, w30=h30), step=1099990, mtime=400.0, archive=None,
                    eval_logs=[], score_event=None)
        row = telemon.score_rows(item)[0]
        self.assertEqual(row[1], '0-1+30-31')
        self.assertEqual(row[2], 4)
        self.assertTrue(row[3].startswith('5.00 '))
        self.assertEqual(row[5], '1,099,990')
        item['mtime'] = 900.0                   # metrics written after scoring: checkpoint unknown
        self.assertTrue(telemon.score_rows(item)[0][5].startswith('?'))

    def test_score_rows_archive_and_none(self):
        item = dict(run='o', halves={}, archive=dict(w0=dict(mean=5.97, life=269.4), last_step=1099930),
                    eval_logs=[], score_event=None, step=None, mtime=None)
        row = telemon.score_rows(item)[0]
        self.assertIn('5.97', row[3])
        self.assertIn('final', row[5])
        none = dict(run='n', halves={}, archive={'last_step': 1}, eval_logs=[], score_event=None)
        self.assertEqual(telemon.score_rows(none), [])

    def test_render_status_idle_and_running(self):
        now = 1_000_000.0
        base = dict(now=now, tz='CST', events=dict(exists=False, order=[], runs={}), procs=[],
                    infos={}, gpu=dict(ok=True, gpus=[dict(index='0', name='GPU', util='3', mem_used='1',
                                                           mem_total='2', temp='40')], apps=[]),
                    host=dict(mem_total_kb=4 * 1048576, mem_avail_kb=2 * 1048576, mem_free_kb=1048576,
                              disk_path='/x', disk_total=2 ** 40, disk_free=2 ** 39))
        text = telemon.render_status(base)
        self.assertIn('tele_L2_gated  not started', text)
        self.assertIn('none', text)
        info = dict(run='tele_L3', dir=True, metrics=True, step=110000, mtime=now - 30, target=1100000)
        run = dict(base, procs=[dict(pid=7, user='u', age=3600, logdir='/l/tele_L3', run='tele_L3', info=info)],
                   infos={'tele_L3': info},
                   events=dict(exists=True, order=['tele_L3'], runs={'tele_L3': dict(
                       n=2, last=dict(ts='2026-12-05T10:00:00', t=now - 3600, event='start', detail='pid 7'),
                       start=dict(ts='2026-12-05T10:00:00', t=now - 3600, event='start', detail=''),
                       score=None)}))
        text = telemon.render_status(run)
        self.assertIn('110,000 / 1,100,000', text)
        self.assertIn('10%', text)
        self.assertIn('30.6 st/s', text)     # fallback: step / seconds since the start event
        text = telemon.render_status(run, {'tele_L3': [[now - 1200, 50000]]})
        self.assertIn('50.0 st/s', text)     # 60000 steps in 1200 s


CSS = """
:root { --primary: #a05e1c; --success: #3f6033; }
/* dark theme */
.dark {
  --background: #101010;
  /* a comment with a brace-less note */
  --primary: #AA0000;
  --accent-soft: rgb(220 167 95 / 0.15);
  --chart-1: #010203;
}
.other { --primary: #123456; }
"""


class Colors(unittest.TestCase):
    def tearDown(self):
        telemon.STY = telemon.Style(False)

    def test_parse_dark_block_only_hex_values(self):
        t = telemon.parse_dark_tokens(CSS)
        self.assertEqual(t, {'background': '#101010', 'primary': '#aa0000', 'chart-1': '#010203'})
        self.assertEqual(telemon.parse_dark_tokens(':root { --a: #ffffff; }'), {})

    def test_load_tokens_from_file_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'tokens.css')
            with open(path, 'w', encoding='utf-8') as f:
                f.write(CSS)
            t = telemon.load_tokens(path)
            self.assertEqual(t['primary'], '#aa0000')                      # from the file
            self.assertEqual(t['danger'], telemon.FALLBACK_TOKENS['danger'])  # filled from the copy
            with mock.patch.dict(os.environ, {'TELEMON_TOKENS': path}):
                self.assertEqual(telemon.load_tokens()['chart-1'], '#010203')
            missing = os.path.join(tmp, 'nope.css')
            self.assertEqual(telemon.load_tokens(missing), telemon.FALLBACK_TOKENS)
            with mock.patch.dict(os.environ, {'TELEMON_TOKENS': missing}):
                self.assertEqual(telemon.load_tokens(), telemon.FALLBACK_TOKENS)

    def test_fallback_has_every_role_used(self):
        for k in ('background', 'foreground', 'muted-foreground', 'border', 'primary', 'accent-foreground',
                  'success', 'warning', 'danger', 'chart-1', 'chart-2', 'chart-3', 'chart-4', 'chart-5'):
            self.assertRegex(telemon.FALLBACK_TOKENS[k], r'^#[0-9a-f]{6}$')

    def test_level_thresholds(self):
        self.assertEqual(telemon.level_role(0), 'success')
        self.assertEqual(telemon.level_role(59.9), 'success')
        self.assertEqual(telemon.level_role(60), 'warning')
        self.assertEqual(telemon.level_role(85), 'warning')
        self.assertEqual(telemon.level_role(85.1), 'danger')
        self.assertEqual(telemon.level_role(100), 'danger')

    def test_gradient_endpoints(self):
        sty = telemon.Style(True)
        stops = sty.heat_stops()
        self.assertEqual(telemon.gradient(stops, 0), telemon.hex_rgb('#372a1f'))      # border
        self.assertEqual(telemon.gradient(stops, 1), telemon.hex_rgb('#e08b66'))      # chart-3
        self.assertEqual(telemon.gradient(stops, 1 / 3), telemon.hex_rgb('#a3c48c'))  # chart-2
        self.assertEqual(telemon.gradient(stops, 2 / 3), telemon.hex_rgb('#dfb75c'))  # warning
        self.assertEqual(telemon.gradient(stops, -5), stops[0])
        self.assertEqual(telemon.gradient(stops, 9), stops[-1])

    def test_paint_and_bar(self):
        off, on = telemon.Style(False), telemon.Style(True)
        self.assertEqual(off.paint('x', 'primary', bold=True), 'x')
        self.assertEqual(on.paint('x', 'primary'), '\x1b[38;2;220;167;95mx\x1b[0m')
        telemon.STY = on
        bar = telemon.STY.bar(50, 10, 'success')
        self.assertEqual(telemon.vlen(bar), 10)
        self.assertIn('38;2;163;196;140', bar)       # filled part: success
        self.assertIn('38;2;55;42;31', bar)          # track: border

    def test_want_color(self):
        class Tty:
            def __init__(self, v): self.v = v
            def isatty(self): return self.v
        self.assertTrue(telemon.want_color(False, Tty(True), {}))
        self.assertFalse(telemon.want_color(True, Tty(True), {}))
        self.assertFalse(telemon.want_color(False, Tty(True), {'NO_COLOR': '1'}))
        self.assertFalse(telemon.want_color(False, Tty(False), {}))

    def test_sparkline(self):
        self.assertEqual(telemon.sparkline([1, 2, 3])[0], telemon.SPARK[0])
        self.assertEqual(telemon.sparkline([1, 2, 3])[-1], telemon.SPARK[-1])
        self.assertEqual(len(telemon.sparkline([1, None, 3])), 3)

    def test_frame_text_redraws_in_place(self):
        f = telemon.frame_text('a\nb')
        self.assertTrue(f.startswith('\x1b[H'))
        self.assertTrue(f.endswith('\x1b[J'))
        self.assertEqual(f.count('\x1b[K'), 2)
        self.assertNotIn('\x1b[2J', f)

    def fixtures(self):
        now = 1_000_000.0
        info = dict(run='tele_L3', dir=True, metrics=True, step=110000, mtime=now - 30, target=1100000)
        status = dict(now=now, tz='CST',
                      events=dict(exists=True, order=['tele_L3', 'tele_L4'], runs={
                          'tele_L3': dict(n=1, last=dict(ts='2026-12-05T10:00:00', t=now - 60, event='start',
                                                         detail='x'), start=None, score=None),
                          'tele_L4': dict(n=1, last=dict(ts='2026-12-05T10:00:00', t=now - 60, event='fail',
                                                         detail=''), start=None, score=None)}),
                      procs=[dict(pid=7, user='u', age=3600, logdir='/l/tele_L3', run='tele_L3', info=info)],
                      infos={'tele_L3': info},
                      gpu=dict(ok=True, gpus=[dict(index='0', name='GPU', util='90', mem_used='10',
                                                   mem_total='100', temp='40')],
                               apps=[dict(pid=7, user='u', mem='5', name='py', args='python x')]),
                      host=dict(mem_total_kb=4 * 1048576, mem_avail_kb=2 * 1048576, mem_free_kb=1048576,
                                disk_path='/x', disk_total=2 ** 40, disk_free=2 ** 39))
        item = LocalFormatting.item(None, {'0': [2, 4.0, 2, 200.0], '1': [1, 5.0, 1, 100.0]}, 60000)
        ref = LocalFormatting.item(None, {'0': [1, 1.0, 1, 50.0], '1': [1, 3.0, 1, 70.0]}, 1099962)
        rets = dict(runs={'tele_L3': item, 'abl_plain': ref, 'tele_L4': dict(dir=False)})
        h = dict(ach=[4, 6], planned=2, life=250.0, seeds=[0, 1], done=True, mtime=500.0, src='x')
        scores = dict(runs={'r': dict(run='r', dir=True, halves=dict(w0=h), step=1, mtime=1.0, archive=None,
                                      eval_logs=[], score_event=None)})
        return status, rets, scores

    def render_all(self):
        status, rets, scores = self.fixtures()
        return '\n'.join([telemon.render_status(status), telemon.render_returns(rets, ['tele_L3', 'tele_L4'],
                                                                                 ['abl_plain'], 50000),
                          telemon.render_scores(scores, ['r'])])

    def test_no_escape_codes_when_off(self):
        telemon.STY = telemon.Style(False)
        self.assertNotIn('\x1b', self.render_all())

    def test_colored_output_has_codes_and_same_visible_text(self):
        status, rets, scores = self.fixtures()

        def panels():
            return '\n'.join([telemon.render_returns(rets, ['tele_L3', 'tele_L4'], ['abl_plain'], 50000),
                              telemon.render_scores(scores, ['r'])])
        telemon.STY = telemon.Style(True)
        colored = panels()
        self.assertIn(';48;2;', colored)             # heatmap tiles and the scale strip
        self.assertIn('[38;2;', colored)
        telemon.STY = telemon.Style(False)
        plain = panels()
        self.assertNotIn('', plain)
        self.assertEqual(len(telemon.ANSI_RE.sub('', colored).splitlines()), len(plain.splitlines()))
        telemon.STY = telemon.Style(True)
        self.assertIn('48;2;', telemon.render_status(status))      # palette strip chips

    def test_status_panel_is_compact(self):
        status, _, _ = self.fixtures()
        telemon.STY = telemon.Style(False)
        lines = telemon.status_lines(status)
        self.assertTrue(all(telemon.vlen(ln) <= telemon.PANEL_W for ln in lines))
        self.assertTrue(lines[0].startswith('box@' + telemon.HOST))
        self.assertEqual(sum(1 for ln in lines if set(ln) == {telemon.RULE}), 1)   # one thin rule
        self.assertTrue(any(ln.startswith('Queue') and 'start' in ln for ln in lines))
        self.assertTrue(any(ln.startswith('GPU') and '90%' in ln for ln in lines))

    def test_bar_row_percent_color_follows_level(self):
        telemon.STY = telemon.Style(True)
        hot = telemon.bar_row('Swap', 90, '6.0 / 7', 'GB')
        cool = telemon.bar_row('Disk', 30, '1 / 3', 'GB')
        self.assertIn('38;2;224;128;111', hot)
        self.assertIn('38;2;163;196;140', cool)
        self.assertEqual(telemon.vlen(hot), telemon.PANEL_W)

    def test_dashboard_side_by_side_when_wide_and_stacked_when_narrow(self):
        status, rets, _ = self.fixtures()
        telemon.STY = telemon.Style(False)
        wide = telemon.dashboard(status, {}, rets, ['tele_L3'], ['abl_plain'], 50000, width=140).splitlines()
        narrow = telemon.dashboard(status, {}, rets, ['tele_L3'], ['abl_plain'], 50000, width=90).splitlines()
        self.assertIn('Returns heatmap', wide[0])           # same line as the header
        self.assertGreater(len(narrow), len(wide))
        self.assertTrue(any(ln.strip().startswith('Returns heatmap') for ln in narrow))
        self.assertTrue(all(ln.startswith(' ') for ln in wide + narrow if ln))     # left margin

    def test_columns_start_and_end_level(self):
        status, rets, _ = self.fixtures()
        telemon.STY = telemon.Style(True)
        info = telemon.status_parts(status)
        heat = telemon.heat_parts(rets, ['tele_L3'], [], 50000, 60)
        art = telemon.art_parts()
        self.assertEqual(len(art[0]), len(telemon.WORDMARK))
        self.assertTrue(all(telemon.vlen(ln) <= telemon.ART_W for ln in art[0] + art[1]))
        cols = telemon.level([art, info, heat])
        self.assertEqual(len({len(c) for c in cols}), 1)
        last = [max(i for i, ln in enumerate(c) if ln) for c in cols]
        self.assertEqual(len(set(last)), 1)                 # bottoms on the same row
        self.assertEqual(cols[1][last[1]], info[1][-1])     # the palette strip closes the panel
        self.assertEqual(cols[2][last[2]], heat[1][-1])     # the length table's scale closes the heatmap
        # a column far shorter than the tallest is left short, not stretched
        tall = (heat[0] + [''] * 40, heat[1])
        cols = telemon.level([info, tall])
        self.assertEqual(cols[0][:len(telemon.stack(*info))], telemon.stack(*info))

    def test_wordmark_needs_color(self):
        telemon.STY = telemon.Style(False)
        self.assertEqual(telemon.art_parts(), ([], []))

    def test_bar_moves_in_half_cells(self):
        telemon.STY = telemon.Style(False)
        self.assertEqual(telemon.STY.bar(0, 10), telemon.TRACK * 10)
        self.assertEqual(telemon.STY.bar(1, 10), telemon.HALF + telemon.TRACK * 9)       # never empty above zero
        self.assertEqual(telemon.STY.bar(25, 10), telemon.FILL * 2 + telemon.HALF + telemon.TRACK * 7)
        self.assertEqual(telemon.STY.bar(100, 10), telemon.FILL * 10)

    def test_half_cell_falls_back_to_the_fill_glyph(self):
        gbk = lambda s: all(c in '━─█' or ord(c) < 128 for c in s)     # has the line, not its half
        try:
            with mock.patch('telemon._can_print', side_effect=gbk):
                telemon.refresh_glyphs()
                self.assertEqual((telemon.FILL, telemon.HALF), ('━', '━'))
            with mock.patch('telemon._can_print', return_value=False):
                telemon.refresh_glyphs()
                self.assertEqual((telemon.FILL, telemon.HALF, telemon.TRACK), ('#', '#', '.'))
        finally:
            telemon.refresh_glyphs()

    def test_gradient_scale_and_tiles_without_color(self):
        telemon.STY = telemon.Style(False)
        lines = telemon.scale_lines(0.0, 4.0, '%.1f', 40)
        self.assertIn('0.0', lines[0])
        self.assertIn('4.0', lines[0])
        self.assertIn('low', lines[1])
        self.assertEqual(telemon.tile('3', '4.52', 0.5), ['  3  ', ' 4.52'])

    def test_cli_no_color_and_non_tty_output_is_plain(self):
        status, rets, _ = self.fixtures()
        for argv, reply in ((['status', '--no-color'], status), (['returns', '--no-color'], rets)):
            out = io.StringIO()
            with mock.patch('telemon.box_call', return_value=reply), \
                    mock.patch('telemon.load_samples', return_value={}), mock.patch('telemon.save_samples'), \
                    contextlib.redirect_stdout(out):
                self.assertEqual(telemon.main(argv), 0)
            self.assertNotIn('\x1b', out.getvalue())
        out = io.StringIO()                         # StringIO is not a TTY: plain without the flag too
        with mock.patch('telemon.box_call', return_value=status), \
                mock.patch('telemon.load_samples', return_value={}), mock.patch('telemon.save_samples'), \
                contextlib.redirect_stdout(out):
            telemon.main(['status'])
        self.assertNotIn('\x1b', out.getvalue())


class Cli(unittest.TestCase):
    def test_unreachable_box_gives_one_line_and_nonzero_exit(self):
        fake = subprocess.CompletedProcess([], 255, b'', b'ssh: connect to host x port 22: Timed out\n')
        err = io.StringIO()
        with mock.patch('subprocess.run', return_value=fake), contextlib.redirect_stderr(err):
            rc = telemon.main(['status'])
        self.assertEqual(rc, 1)
        self.assertEqual(len(err.getvalue().strip().splitlines()), 1)
        self.assertIn('unreachable', err.getvalue())

    def test_transient_maxstartups_is_retried(self):
        bad = subprocess.CompletedProcess([], 255, b'', b'kex_exchange_identification: Exceeded MaxStartups\n')
        good = subprocess.CompletedProcess([], 0, b'banner\n{"ok": 1}\n', b'')
        with mock.patch('subprocess.run', side_effect=[bad, good]), mock.patch('time.sleep'):
            self.assertEqual(telemon.box_call({'mode': 'x'}), {'ok': 1})

    def test_parser(self):
        a = telemon.build_parser().parse_args(['returns', 'tele_L3', '--bin', '25000', '--ref', 'a,b'])
        self.assertEqual((a.runs, a.bin, a.ref), (['tele_L3'], 25000, 'a,b'))
        self.assertEqual(telemon.build_parser().parse_args(['log', 'r']).n, 40)
        watch = telemon.build_parser().parse_args(['watch'])
        self.assertEqual((watch.every, watch.heat_every), (5, 120))


if __name__ == '__main__':
    unittest.main()
