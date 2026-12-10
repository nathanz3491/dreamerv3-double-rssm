#!/usr/bin/env python3
"""telemon: read-only monitor for DreamerV3-on-Craftax training runs on the GPU box.

Runs on the Windows PC, Python 3 standard library only. Every command makes one
`ssh SummerSchool` call that pipes a small python3 script to the box; the script
only reads files (metrics.jsonl streamed line by line, tele_status.txt, config.yaml,
logs), calls nvidia-smi and ps, and prints compact JSON. Tables are formatted here.

  python telemon.py status
  python telemon.py returns [RUN ...] [--bin 50000] [--ref abl_plain,next_nomask]
  python telemon.py scores [RUN ...]
  python telemon.py log RUN [-n 40]
  python telemon.py watch [--every 5] [--heat-every 120]

See README.md. The box is team-shared: nothing here starts, stops or writes anything
there, and the remote script runs under `nice`.
"""

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time

HOST = os.environ.get('TELEMON_HOST', 'SummerSchool')
# What the queue trains, in order: from 2026-12-09 ~/run_gated.sh, the gated-goals design
# (docs/design-gated-goals.md), then from 2026-12-10 ~/run_known.sh, the known-goal manager
# diagnostic (docs/design-known-goals.md). The ungated depth queue before them was tele_L3,
# tele_L1, tele_L4, tele_L2.
QUEUE_RUNS = ['tele_L2_gated', 'tele_L3_gated', 'tele_L2_known']
# ~/tele_650k.sh copies these runs' first checkpoint past 650k steps to <run>_650k and scores it
# while they train on (not the known-goal diagnostic).
READ_SUFFIX = '_650k'
READ_RUNS = [r + READ_SUFFIX for r in QUEUE_RUNS if r != 'tele_L2_known']
# The gated runs are compared with the same depths ungated and the plain agent (design §3).
DEFAULT_REFS = ['tele_L2', 'tele_L3', 'tele_L1']
DEFAULT_BIN = 50_000
TAIL_STEPS = 100_000
RATE_WINDOW = 30 * 60
RUN_RE = re.compile(r'^[A-Za-z0-9_.-]+$')

# --------------------------------------------------------------------------
# Remote script. Executed on the box by `python3 -`, argv[1] = base64(JSON args).
# Kept dependency-free (python 3.10 stdlib). The tests exec it locally with
# TELEMON_LOGDIR pointing at a fixture directory.
# --------------------------------------------------------------------------
REMOTE = r'''
import sys, os, re, json, time, base64, subprocess, collections, glob, shutil

HOME = os.path.expanduser('~')
LOG = os.environ.get('TELEMON_LOGDIR') or os.path.join(HOME, 'logdir')
SCORE_KEYS = ('episode/score', 'episode/return')
LEN_KEYS = ('episode/length',)
STEP_RE = re.compile(rb'^\{"step": *(\d+)')
EP_RE = re.compile(r'^\s+ep\s+(\d+)/(\d+)\s+world\s+(\w+)\s+.*?\s(\d+) ach\b', re.M)


def to_epoch(ts):
    try:
        return time.mktime(time.strptime(ts, '%Y-%m-%dT%H:%M:%S'))
    except ValueError:
        return None


def read_events():
    """tele_status.txt -> per-run summary (last event, last start/retry, counts)."""
    order, runs = [], {}
    try:
        f = open(os.path.join(LOG, 'tele_status.txt'), encoding='utf-8', errors='replace')
    except OSError:
        return dict(exists=False, order=order, runs=runs)
    with f:
        for line in f:
            p = line.split(None, 3)
            if len(p) < 3:
                continue
            t = to_epoch(p[0])
            if t is None:
                continue
            ev = dict(ts=p[0], t=t, run=p[1], event=p[2],
                      detail=p[3].strip() if len(p) > 3 else '')
            r = runs.setdefault(ev['run'], dict(n=0, last=None, start=None, score=None))
            if ev['run'] not in order:
                order.append(ev['run'])
            r['n'] += 1
            r['last'] = ev
            if ev['event'] in ('start', 'retry'):
                r['start'] = ev
            if ev['event'] == 'score':
                r['score'] = ev
    return dict(exists=True, order=order, runs=runs)


def tail_bytes(path, n=262144):
    try:
        size = os.path.getsize(path)
        with open(path, 'rb') as f:
            f.seek(max(0, size - n))
            return f.read()
    except OSError:
        return None


def last_step(path):
    """Step of the last complete line (a half-written last line is skipped)."""
    data = tail_bytes(path)
    if not data:
        return None
    for raw in reversed(data.split(b'\n')):
        raw = raw.strip()
        if not raw.endswith(b'}'):
            continue
        m = STEP_RE.match(raw)
        if m:
            return int(m.group(1))
    return None


def target_steps(cfg):
    """run.steps from config.yaml (the `run:` block, indent 2)."""
    try:
        f = open(cfg, encoding='utf-8', errors='replace')
    except OSError:
        return None
    inrun = False
    with f:
        for line in f:
            if re.match(r'^run:\s*$', line):
                inrun = True
            elif inrun:
                if line.strip() and not line[0].isspace():
                    break
                m = re.match(r'^\s+steps:\s*([0-9.eE+]+)', line)
                if m:
                    try:
                        return int(float(m.group(1)))
                    except ValueError:
                        return None
    return None


def run_info(run):
    d = os.path.join(LOG, run)
    m = os.path.join(d, 'metrics.jsonl')
    info = dict(run=run, dir=os.path.isdir(d), metrics=os.path.isfile(m), step=None,
                mtime=None, size=None, target=None)
    if info['metrics']:
        st = os.stat(m)
        info.update(mtime=st.st_mtime, size=st.st_size, step=last_step(m))
    info['target'] = target_steps(os.path.join(d, 'config.yaml'))
    return info


def ps_list():
    try:
        out = subprocess.run(['ps', '-eo', 'pid,user:20,etimes,args', '--no-headers'],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        p = line.split(None, 3)
        if len(p) == 4 and p[0].isdigit():
            rows.append(dict(pid=int(p[0]), user=p[1],
                             age=int(p[2]) if p[2].isdigit() else None, args=p[3]))
    return rows


def training_procs(rows):
    out = []
    for r in rows:
        toks = r['args'].split()
        if not toks or not os.path.basename(toks[0]).startswith('python'):
            continue                          # wrappers such as `timeout ... python` are not the trainer
        if not any(t.endswith('dreamerv3/main.py') for t in toks):
            continue
        ld = None
        for i, t in enumerate(toks):
            if t == '--logdir' and i + 1 < len(toks):
                ld = toks[i + 1]
            elif t.startswith('--logdir='):
                ld = t.split('=', 1)[1]
        if ld:
            ld = os.path.expanduser(ld).rstrip('/')
            out.append(dict(pid=r['pid'], user=r['user'], age=r['age'], logdir=ld,
                            run=os.path.basename(ld)))
    return out


def smi(args):
    try:
        p = subprocess.run(['nvidia-smi'] + args + ['--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    if p.returncode != 0:
        return None
    return [[c.strip() for c in ln.split(',')] for ln in p.stdout.splitlines() if ln.strip()]


def gpu_info(rows):
    gpus, apps = [], []
    g = smi(['--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu'])
    for x in g or []:
        gpus.append(dict(index=x[0], name=x[1], util=x[2], mem_used=x[3], mem_total=x[4], temp=x[5]))
    a = smi(['--query-compute-apps=pid,used_memory,process_name'])
    byp = {r['pid']: r for r in rows}
    for x in a or []:
        if not x[0].isdigit():
            continue
        r = byp.get(int(x[0]), {})
        apps.append(dict(pid=int(x[0]), mem=x[1], name=x[2], user=r.get('user'),
                         args=(r.get('args') or '')[:120]))
    return dict(ok=g is not None, gpus=gpus, apps=apps)


def host_info():
    mem = {}
    try:
        for line in open('/proc/meminfo'):
            k, v = line.split(':', 1)
            mem[k] = int(v.split()[0])
    except Exception:
        pass
    d = LOG if os.path.isdir(LOG) else HOME
    du = shutil.disk_usage(d)
    return dict(mem_total_kb=mem.get('MemTotal'), mem_avail_kb=mem.get('MemAvailable'),
                mem_free_kb=mem.get('MemFree'), disk_path=d, disk_total=du.total,
                disk_free=du.free)


def cmd_status(a):
    rows = ps_list()
    procs = training_procs(rows)
    ev = read_events()
    names = list(ev['order'])
    for p in procs:
        if p['run'] not in names:
            names.append(p['run'])
    for n in a.get('queue_runs', []):
        if n not in names:
            names.append(n)
    infos = {n: run_info(n) for n in names}
    for p in procs:
        p['info'] = infos[p['run']]
    return dict(now=time.time(), tz=time.strftime('%Z'), user=os.environ.get('USER') or os.path.basename(HOME),
                events=ev, procs=procs,
                infos=infos, gpu=gpu_info(rows), host=host_info())


def scan(path, binsize):
    """Stream metrics.jsonl: per-bin sums of episode score/length + last-100k window."""
    bins = {}
    tail = collections.deque()
    mx = 0
    total = 0
    with open(path, 'rb') as f:
        for raw in f:
            if b'"episode/' not in raw:
                continue
            try:
                d = json.loads(raw)
                step = int(d['step'])
            except (ValueError, KeyError, TypeError):
                continue                      # half-written or odd line
            sc = next((d[k] for k in SCORE_KEYS if k in d), None)
            ln = next((d[k] for k in LEN_KEYS if k in d), None)
            if sc is None:
                continue
            sc = float(sc)
            ln = float(ln) if ln is not None else None
            b = bins.setdefault(step // binsize, [0, 0.0, 0, 0.0])
            b[0] += 1
            b[1] += sc
            if ln is not None:
                b[2] += 1
                b[3] += ln
            total += 1
            mx = max(mx, step)
            tail.append((step, sc, ln))
            while tail and tail[0][0] <= mx - 100000:
                tail.popleft()
    return bins, list(tail), total


def cmd_returns(a):
    binsize = int(a['bin'])
    out = {}
    for run in a['runs']:
        info = run_info(run)
        item = dict(info)
        if info['metrics']:
            try:
                bins, tail, total = scan(os.path.join(LOG, run, 'metrics.jsonl'), binsize)
            except OSError as e:
                item['error'] = str(e)
                out[run] = item
                continue
            last = info['step'] or 0
            if tail:
                last = max(last, max(t[0] for t in tail))
                tail = [t for t in tail if t[0] > last - 100000]
            lens = [t[2] for t in tail if t[2] is not None]
            item.update(bins={str(k): v for k, v in bins.items()}, episodes=total,
                        last=last, tail_n=len(tail),
                        tail_score=sum(t[1] for t in tail) / len(tail) if tail else None,
                        tail_len=sum(lens) / len(lens) if lens else None)
        out[run] = item
    return dict(now=time.time(), runs=out, bin=binsize)


def parse_eval_log(text):
    eps = [(int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)))
           for m in EP_RE.finditer(text)]
    if not eps:
        return None
    life = re.search(r'^lifespan\s+mean\s+([\d.]+)', text, re.M)
    seeds = re.search(r'^worlds\s+seeds\s+(\d+)\.\.(\d+)', text, re.M)
    return dict(ach=[e[3] for e in eps], planned=eps[-1][1],
                hashes=sorted(set(e[2] for e in eps)),
                life=float(life.group(1)) if life else None,
                seeds=[int(seeds.group(1)), int(seeds.group(2))] if seeds else None,
                done=bool(re.search(r'^achieve\s+final', text, re.M)))


def read_log(path, maxbytes=4000000):
    try:
        st = os.stat(path)
        if st.st_size > maxbytes:
            return None, None
        with open(path, encoding='utf-8', errors='replace') as f:
            return f.read(), st.st_mtime
    except OSError:
        return None, None


def read_archive():
    res = {}
    cur = None
    try:
        f = open(os.path.join(LOG, 'archived_runs.txt'), encoding='utf-8', errors='replace')
        mtime = os.path.getmtime(os.path.join(LOG, 'archived_runs.txt'))
    except OSError:
        return res
    num = r'(None|[\d.]+)(?:\s*\(life ([\d.]+)\))?'
    with f:
        for line in f:
            m = re.match(r'^== (\S+)\s+last step (\S+)', line)
            if m:
                cur = m.group(1)
                res[cur] = dict(last_step=int(m.group(2)) if m.group(2).isdigit() else None,
                                mtime=mtime)
                continue
            m = re.match(r'^\s+score w0-29: ' + num + r'\s+w30-59: ' + num, line)
            if m and cur:
                for half, mean, life in (('w0', m.group(1), m.group(2)),
                                         ('w30', m.group(3), m.group(4))):
                    if mean != 'None':
                        res[cur][half] = dict(mean=float(mean),
                                              life=float(life) if life else None)
    return res


def cmd_scores(a):
    archive = read_archive()
    ev = read_events()
    evalfiles = sorted(glob.glob(os.path.join(LOG, '*eval*.log')))
    out = {}
    for run in a['runs']:
        info = run_info(run)
        item = dict(run=run, dir=info['dir'], step=info['step'], mtime=info['mtime'],
                    halves={}, archive=None, eval_logs=[], score_event=None)
        for half, name in (('w0', run + '.log'), ('w30', 'w30_' + run + '.log')):
            text, mt = read_log(os.path.join(LOG, 'rescore', name))
            parsed = parse_eval_log(text) if text else None
            if parsed:
                parsed['mtime'] = mt
                parsed['src'] = 'rescore/' + name
                item['halves'][half] = parsed
        if run in archive:
            item['archive'] = archive[run]
        if not item['halves'] and run not in archive:
            for p in evalfiles:
                text, mt = read_log(p)
                if not text:
                    continue
                m = re.search(r'^=== \d+ episodes, \w+ policy from (\S+) ===', text, re.M)
                if m and os.path.basename(m.group(1).rstrip('/')) == run:
                    parsed = parse_eval_log(text)
                    if parsed:
                        parsed['mtime'] = mt
                        parsed['src'] = os.path.basename(p)
                        item['eval_logs'].append(parsed)
        r = ev['runs'].get(run)
        if r and r['score']:
            item['score_event'] = r['score']
        out[run] = item
    return dict(now=time.time(), runs=out)


ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')


def cmd_log(a):
    run, n = a['run'], int(a['n'])
    cands = [os.path.join(LOG, run + '.log')]
    cands += sorted(glob.glob(os.path.join(LOG, run, '*.log')))
    cands += sorted(glob.glob(os.path.join(LOG, run, 'stdout*')))
    for p in cands:
        if os.path.isfile(p):
            data = tail_bytes(p, 262144) or b''
            text = ANSI.sub('', data.decode('utf-8', 'replace'))
            lines = [x.rstrip() for x in re.split(r'[\r\n]+', text) if x.strip()]
            return dict(now=time.time(), path=p, mtime=os.path.getmtime(p),
                        size=os.path.getsize(p), lines=lines[-n:])
    return dict(now=time.time(), path=None, tried=cands[:1], dir=os.path.isdir(os.path.join(LOG, run)))


def main():
    a = json.loads(base64.b64decode(sys.argv[1]))
    fn = dict(status=cmd_status, returns=cmd_returns, scores=cmd_scores, log=cmd_log)[a['mode']]
    sys.stdout.write(json.dumps(fn(a)) + '\n')


if __name__ == '__main__':
    main()
'''


# --------------------------------------------------------------------------
# ssh transport
# --------------------------------------------------------------------------
class BoxError(Exception):
    pass


def box_call(args, timeout=600):
    """Run the remote script with JSON args; return the decoded JSON reply."""
    payload = base64.b64encode(json.dumps(args).encode()).decode()
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', HOST,
           'LC_ALL=C nice -n 19 python3 - ' + payload]
    err = ''
    for attempt in range(3):
        try:
            p = subprocess.run(cmd, input=REMOTE.encode(), capture_output=True, timeout=timeout)
        except FileNotFoundError:
            raise BoxError('ssh not found on PATH')
        except subprocess.TimeoutExpired:
            raise BoxError('box call timed out after %ds' % timeout)
        err = p.stderr.decode('utf-8', 'replace').strip()
        if p.returncode == 0:
            break
        transient = any(s in err for s in ('MaxStartups', 'Connection closed', 'kex_exchange',
                                           'Connection reset'))
        if p.returncode == 255 and transient and attempt < 2:
            time.sleep(5 * (attempt + 1))
            continue
        break
    if p.returncode != 0:
        lines = [x for x in err.splitlines() if x.strip()]
        kind = 'unreachable' if p.returncode == 255 else 'remote error'
        raise BoxError('box %s (%s): %s' % (kind, HOST, lines[-1] if lines else 'exit %d' % p.returncode))
    for line in reversed(p.stdout.decode('utf-8', 'replace').splitlines()):
        if line.startswith('{'):
            return json.loads(line)
    raise BoxError('box returned no JSON')


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------
def _can_print(s):
    enc = getattr(sys.stdout, 'encoding', None) or 'ascii'
    try:
        s.encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


GLYPHS = dict(PM=('±', '+/-'), RULE=('─', '-'), BLOCK=('█', '#'), FILL=('━', '#'), HALF=('╸', '#'),
              TRACK=('━', '.'),
              SPARK=('▁▂▃▄▅▆▇█', '._-~=+*#'), DOT=('·', '-'), DASH=('—', '-'), ARROW=('→', '->'),
              ELL=('…', '...'))


def refresh_glyphs():
    """Pick the unicode glyph where stdout's encoding can print it, else the ASCII one."""
    g = globals()
    for name, (uni, asc) in GLYPHS.items():
        g[name] = uni if _can_print(uni) else asc
    if g['HALF'] != GLYPHS['HALF'][0]:
        # Some encodings (GBK) have the heavy line but not its half: draw a whole cell
        # rather than mix an ASCII '#' into a line of box characters.
        g['HALF'] = g['FILL']


refresh_glyphs()


# --------------------------------------------------------------------------
# colors: Meridian dark tokens, 24-bit ANSI
# --------------------------------------------------------------------------
DEFAULT_TOKENS = r'C:\Users\64887\design-system\.meridian\data-grid\styles\meridian-tokens.css'

# Built-in copy of the `.dark { ... }` values in meridian-tokens.css, used only when
# that file cannot be read. The file stays the source of truth.
FALLBACK_TOKENS = {
    'background': '#1b1410', 'foreground': '#f3eadb', 'muted-foreground': '#b0a089',
    'border': '#372a1f', 'primary': '#dca75f', 'accent-foreground': '#eac08a',
    'success': '#a3c48c', 'warning': '#dfb75c', 'danger': '#e0806f',
    'chart-1': '#e0ac62', 'chart-2': '#a3c48c', 'chart-3': '#e08b66',
    'chart-4': '#d4888f', 'chart-5': '#b9a6cf',
}
HEX_RE = re.compile(r'^#([0-9a-fA-F]{6})$')
ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')


def parse_dark_tokens(css):
    """Name -> '#rrggbb' for the hex custom properties inside the `.dark { }` block."""
    m = re.search(r'(?<![\w-])\.dark\s*\{', css)
    if not m:
        return {}
    end = css.find('}', m.end())
    body = css[m.end():end if end >= 0 else len(css)]
    body = re.sub(r'/\*.*?\*/', '', body, flags=re.S)
    out = {}
    for name, val in re.findall(r'--([\w-]+)\s*:\s*([^;]+);', body):
        val = val.strip()
        if HEX_RE.match(val):
            out[name] = val.lower()
    return out


def load_tokens(path=None):
    """Tokens from $TELEMON_TOKENS (default DEFAULT_TOKENS); the built-in copy only if
    the file is missing or has no .dark block. Missing keys are filled from the copy."""
    path = path or os.environ.get('TELEMON_TOKENS') or DEFAULT_TOKENS
    tokens = dict(FALLBACK_TOKENS)
    try:
        with open(path, encoding='utf-8') as f:
            tokens.update(parse_dark_tokens(f.read()))
    except OSError:
        pass
    return tokens


def hex_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def gradient(stops, t):
    """Linear RGB interpolation over evenly spaced stops; t clamped to 0..1."""
    t = min(1.0, max(0.0, t))
    pos = t * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    return mix(stops[i], stops[i + 1], pos - i)


def level_role(pct):
    """Bar color by load: success under 60%, warning up to 85%, danger above."""
    return 'success' if pct < 60 else 'warning' if pct <= 85 else 'danger'


EVENT_ROLES = {'queued': 'muted-foreground', 'start': 'primary', 'retry': 'primary',
               'done': 'success', 'fail': 'danger', 'stall': 'danger', 'stalled': 'danger',
               'stopped': 'danger', 'score': 'chart-5'}


class Style:
    """Paints text with 24-bit ANSI when `on`; returns it unchanged otherwise."""

    def __init__(self, on=False, tokens=None):
        self.on = on
        self.tokens = dict(FALLBACK_TOKENS if tokens is None else tokens)

    def rgb(self, role):
        return hex_rgb(self.tokens[role])

    def paint(self, text, role=None, bold=False, bg=None, rgb=None):
        if not self.on or text == '':
            return text
        codes = []
        if bold:
            codes.append('1')
        col = rgb or (self.rgb(role) if role else None)
        if col:
            codes.append('38;2;%d;%d;%d' % col)
        if bg:
            codes.append('48;2;%d;%d;%d' % bg)
        return '\x1b[%sm%s\x1b[0m' % (';'.join(codes), text) if codes else text

    def heat_stops(self):
        return [self.rgb(k) for k in ('border', 'chart-2', 'warning', 'chart-3')]

    def bar(self, pct, width=14, role=None):
        """Thin bar: a heavy line in the level color over the same line in the border color.
        It moves in half cells, and any value above zero shows at least one."""
        pct = min(100.0, max(0.0, pct))
        halves = int(round(width * 2 * pct / 100))
        if pct > 0 and halves == 0:
            halves = 1
        full, half = divmod(halves, 2)
        role = role or level_role(pct)
        return self.paint(FILL * full + HALF * half, role) + self.paint(TRACK * (width - full - half), 'border')


STY = Style(False)


def vlen(s):
    return len(ANSI_RE.sub('', s))


def pad(s, w, left=True):
    gap = ' ' * max(0, w - vlen(s))
    return s + gap if left else gap + s


def kv(label, value, bold=True):
    return STY.paint(label, 'accent-foreground') + ' ' + STY.paint(str(value), 'foreground', bold=bold)


def dim(s):
    return STY.paint(s, 'muted-foreground')


def title(s):
    return STY.paint(s, 'primary', bold=True)


def header_line(text, right=''):
    """Panel header: title left, muted note right, one thin rule under it."""
    width = min(max(term_width(), 60), 100)
    return '\n'.join([split_row(title(text), dim(right), width), thin_rule(width)])


def want_color(no_color_flag=False, stream=None, environ=None):
    environ = os.environ if environ is None else environ
    stream = stream or sys.stdout
    return not (no_color_flag or environ.get('NO_COLOR') or not stream.isatty())


def enable_vt():
    """Turn on ANSI processing for the Windows console (no-op elsewhere)."""
    if os.name != 'nt':
        return True
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        return bool(k.SetConsoleMode(h, mode.value | 0x0004))   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        return False


def setup_output(no_color=False):
    """UTF-8 stdout on a real console, VT processing, and the global style."""
    global STY
    tty = sys.stdout.isatty()
    if tty and os.name == 'nt' and not os.environ.get('PYTHONIOENCODING'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    on = want_color(no_color)
    if on and not enable_vt():
        on = False
    refresh_glyphs()
    STY = Style(on, load_tokens() if on else None)


def fmt_int(n):
    return '-' if n is None else '{:,}'.format(int(n))


def fmt_dur(sec):
    if sec is None or sec < 0:
        return '-'
    sec = int(sec)
    d, r = divmod(sec, 86400)
    h, r = divmod(r, 3600)
    m = r // 60
    if d:
        return '%dd %02dh' % (d, h)
    if h:
        return '%dh %02dm' % (h, m)
    return '%dm' % m if m else '%ds' % sec


def fmt_ago(now, t):
    return '-' if t is None else fmt_dur(now - t) + ' ago'


def fmt_stamp(t):
    return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t))


def gib(kb):
    return '-' if kb is None else '%.1f GiB' % (kb / 1048576)


def table(headers, rows, left=(0,)):
    """Plain aligned columns. `left` = column indexes that are left-aligned."""
    rows = [[str(c) for c in r] for r in rows]
    w = [max(vlen(h), *(vlen(r[i]) for r in rows)) if rows else vlen(h) for i, h in enumerate(headers)]

    def line(cells):
        return '  '.join(pad(c, w[i], i in left) for i, c in enumerate(cells)).rstrip()
    out = [line([STY.paint(h, 'accent-foreground') for h in headers]),
           STY.paint(RULE * (sum(w) + 2 * (len(w) - 1)), 'border')]
    out += [line(r) for r in rows]
    return '\n'.join(out)


def klabel(step):
    return '%dk' % (step // 1000) if step % 1000 == 0 else str(step)


# --------------------------------------------------------------------------
# steps/second: the metrics lines carry no wall-clock time, so keep our own samples
# --------------------------------------------------------------------------
def cache_path():
    p = os.environ.get('TELEMON_CACHE')
    if p:
        return p
    base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    return os.path.join(base, 'telemon', 'samples.json')


def load_samples():
    try:
        with open(cache_path(), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_samples(samples):
    p = cache_path()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(samples, f)
    except OSError:
        pass


def record_sample(samples, run, now, step, keep=2 * 3600):
    lst = [s for s in samples.get(run, []) if now - s[0] <= keep and s[0] < now]
    if step is not None:
        if lst and step < lst[-1][1]:
            lst = []                      # step went backwards: run restarted
        lst.append([now, step])
    samples[run] = lst


def rate_from_samples(samples, now, step, window=RATE_WINDOW, min_span=60):
    """(steps/s, span seconds) from the oldest sample inside the window, or None."""
    for t, s in samples:
        if now - t <= window and now - t >= min_span and step is not None and step >= s:
            return (step - s) / (now - t), now - t
    return None


def avg_rate(step, start_t, now):
    if step is None or start_t is None or now - start_t < 60:
        return None
    return step / (now - start_t)


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------
HEAT_BIN = 100_000     # bin size of the heatmap beside `status` and in `watch`
PANEL_W = 50          # key/value panel width
KEY_W = 9             # amber key column
BAR_W = 14            # thin bar width
TILE_W = 5            # heatmap tile width (plus one gap)
LABEL_W = 14          # heatmap row label width
MARGIN = 1            # blank columns left of the dashboard
ART_GAP = 3           # between the wordmark and the panel
HEAT_GAP = 5          # between the panel and the heatmap
MIN_TILES = 5         # the heatmap is only put beside the panel if this many tiles fit in a row
PIN_SLACK = 6         # columns this close in height are made to end on the same row


def term_width():
    return shutil.get_terminal_size((80, 24)).columns


def trunc(s, n):
    return s if len(s) <= n else s[:max(0, n - len(ELL))] + ELL


def row(key, body=''):
    return STY.paint(key.ljust(KEY_W), 'accent-foreground') + body


def val(main, rest=''):
    return STY.paint(str(main), 'foreground', bold=True) + (dim(' ' + rest) if rest else '')


def bar_row(key, pct, main, rest='', role=None, width=PANEL_W):
    """key | thin bar | value | percent right-aligned in the bar's color."""
    role = role or level_role(pct)
    pct_s = STY.paint('%d%%' % round(pct) if pct >= 10 or pct == 0 else '%.1f%%' % pct, role)
    mid = STY.bar(pct, BAR_W, role) + ' ' + val(main, rest)
    gap = ' ' * max(1, width - KEY_W - vlen(mid) - vlen(pct_s))
    return row(key, mid + gap + pct_s)


def split_row(left, right, width):
    return left + ' ' * max(1, width - vlen(left) - vlen(right)) + right


def thin_rule(width):
    return STY.paint(RULE * width, 'border')


def clock_text(now):
    t = time.localtime(now)
    return '%s %d %s %s' % (time.strftime('%a %b', t), t.tm_mday, DOT, time.strftime('%H:%M', t))


def palette_strip():
    """One thin continuous strip: chips touching on a single line."""
    roles = ['primary', 'warning', 'success', 'chart-3', 'chart-4', 'chart-5', 'foreground', 'muted-foreground']
    if not STY.on:
        return ''
    return ''.join(STY.paint(' ' * 4, bg=STY.rgb(r)) for r in roles)


def gb(mib):
    return '%.1f' % (float(mib) / 1024)


def proc_label(a):
    m = re.search(r'--logdir[= ]\S*?/([^/\s]+)/?(?:\s|$)', a.get('args') or '')
    if m and 'main.py' in (a.get('args') or ''):
        return m.group(1)
    return os.path.basename((a.get('args') or a.get('name') or '?').split()[0])


def status_parts(d, samples=None, width=PANEL_W):
    """The key/value panel as (rows, closing rows). The closing rows are the palette
    strip, kept apart so the dashboard can put it on the panel's last row."""
    now = d['now']
    samples = {} if samples is None else samples
    ev, infos = d['events'], d['infos']
    procs = {p['run']: p for p in d['procs']}
    who = (STY.paint(d.get('user') or 'box', 'primary', bold=True) + dim('@')
           + STY.paint(HOST, 'foreground', bold=True))
    out = [split_row(who, dim(clock_text(now)), width), thin_rule(width)]
    names = list(ev['order'])
    for n in QUEUE_RUNS + [p['run'] for p in d['procs']]:
        if n not in names:
            names.append(n)
    for i, n in enumerate(names):
        r = ev['runs'].get(n)
        info = infos.get(n, {})
        key = 'Queue' if i == 0 else ''
        name = STY.paint(n, 'foreground', bold=True)
        if r:
            last = r['last']
            body = '%s  %s %s %s' % (name, STY.paint(last['event'], EVENT_ROLES.get(last['event'], 'foreground'),
                                                      bold=True), dim(DOT), dim(fmt_dur(now - last['t']) + ' ago'))
            room = width - KEY_W - vlen(body) - 3
            if last['detail'] and room > 8:
                body += ' ' + dim(DOT + ' ' + trunc(last['detail'], room - 2))
        elif n in procs or info.get('metrics'):
            body = '%s  %s' % (name, dim('running' if n in procs else 'has metrics'))
        else:
            body = '%s  %s' % (name, dim('not started'))
        out.append(row(key, body))
    if not ev['exists']:
        out.append(row('', dim('(no tele_status.txt yet)')))
    out.append('')
    if not d['procs']:
        out.append(row('Train', dim('none')))
    for p in d['procs']:
        info = p['info']
        run = p['run']
        step, target = info.get('step'), info.get('target')
        name = STY.paint(run, 'primary', bold=True)
        rest = [p['user'], 'up ' + fmt_dur(p['age'])]
        full = (' %s ' % dim(DOT)).join([name, 'pid %d' % p['pid']] + rest)
        if KEY_W + vlen(full) > width:               # the pid is the part to give up
            full = (' %s ' % dim(DOT)).join([name] + rest)
        out.append(row('Train', full))
        if step is not None and target:
            out.append(bar_row('Step', 100 * step / target, '%s / %s' % (fmt_int(step), fmt_int(target)),
                               role='success', width=width))
        else:
            out.append(row('Step', val(fmt_int(step))))
        rate, how = None, ''
        got = rate_from_samples(samples.get(run, []), now, step)
        if got:
            rate, how = got[0], ''
        else:
            start = ev['runs'].get(run, {}).get('start')
            r2 = avg_rate(step, start['t'] if start else None, now)
            if r2:
                rate, how = r2, 'rough'
        if rate:
            out.append(row('Rate', val('%.1f' % rate, 'st/s' + (' ' + DOT + ' ' + how if how else ''))))
            if step is not None and target and target > step:
                sec = (target - step) / rate
                out.append(row('ETA', val(fmt_dur(sec), '%s %s' % (
                    DOT, time.strftime('%a %H:%M', time.localtime(now + sec))))))
        else:
            out.append(row('Rate', dim(DASH + ' (needs 2 samples)')))
        if info.get('mtime') is not None:
            age = now - info['mtime']
            line = val(fmt_dur(age), 'ago')
            if age > 600:
                line += '  ' + STY.paint('stalled?', 'danger', bold=True)
            out.append(row('Metrics', line))
    out.append('')
    g = d['gpu']
    if not g['ok']:
        out.append(row('GPU', dim('nvidia-smi unavailable')))
    for x in g['gpus']:
        util = float(x['util']) if x['util'].replace('.', '').isdigit() else 0.0
        mu, mt = float(x['mem_used']), float(x['mem_total'])
        short = x['name'].replace('NVIDIA ', '').replace('GeForce ', '')
        out.append(bar_row('GPU', util, short, '%s %s C' % (DOT, x['temp']), width=width))
        out.append(bar_row('VRAM', 100 * mu / mt if mt else 0, '%s / %s' % (gb(mu), gb(mt)), 'GB', width=width))
    apps = g['apps']
    for i, a in enumerate(apps[:4]):
        out.append(row('Procs' if i == 0 else '', '%s %s %s' % (
            val(gb(a['mem']), 'GB'), dim(DOT), trunc('%s %s %s' % (proc_label(a), DOT, a.get('user') or '?'),
                                                      width - KEY_W - 12))))
    if len(apps) > 4:
        out.append(row('', dim('+%d more' % (len(apps) - 4))))
    h = d['host']
    if h['mem_total_kb'] and h['mem_avail_kb'] is not None:
        used = h['mem_total_kb'] - h['mem_avail_kb']
        out.append(bar_row('RAM', 100 * used / h['mem_total_kb'],
                           '%.1f / %.1f' % (used / 1048576, h['mem_total_kb'] / 1048576), 'GB', width=width))
    if h['disk_total']:
        used = h['disk_total'] - h['disk_free']
        out.append(bar_row('Disk', 100 * used / h['disk_total'],
                           '%.0f / %.0f' % (used / 2**30, h['disk_total'] / 2**30), 'GB', width=width))
    strip = palette_strip()
    return out, [strip] if strip else []


def stack(body, tail):
    """A column on its own: the rows, a blank, the closing rows."""
    return body + ([''] + tail if tail else [])


def status_lines(d, samples=None, width=PANEL_W):
    """The key/value panel as a list of lines."""
    return stack(*status_parts(d, samples, width))


def render_status(d, samples=None):
    return '\n'.join(status_lines(d, samples))


# The wordmark, in the block lettering of the mm login banner (figlet "ANSI Shadow"):
# solid faces with a thin drawn shadow.
WORDMARK = [
    '████████╗███████╗██╗     ███████╗',
    '╚══██╔══╝██╔════╝██║     ██╔════╝',
    '   ██║   █████╗  ██║     █████╗  ',
    '   ██║   ██╔══╝  ██║     ██╔══╝  ',
    '   ██║   ███████╗███████╗███████╗',
    '   ╚═╝   ╚══════╝╚══════╝╚══════╝',
    '',
    '███╗   ███╗ ██████╗ ███╗   ██╗',
    '████╗ ████║██╔═══██╗████╗  ██║',
    '██╔████╔██║██║   ██║██╔██╗ ██║',
    '██║╚██╔╝██║██║   ██║██║╚██╗██║',
    '██║ ╚═╝ ██║╚██████╔╝██║ ╚████║',
    '╚═╝     ╚═╝ ╚═════╝ ╚═╝  ╚═══╝',
]
ART_W = max(len(ln) for ln in WORDMARK)
WORD_ROWS = 6          # rows per word: the face gradient restarts on each
COMMANDS = [('status', 'queue, run, GPU, disk'), ('returns', 'return and length bins'),
            ('scores', '60-world test scores'), ('log', 'tail of a run log'),
            ('watch', 'repeat status + returns')]


def art_parts():
    """The left column as (rows, closing rows): the wordmark, then the command list.
    Color only: the lettering is nothing without its two tones. Empty if it cannot be drawn."""
    if not STY.on or not _can_print(''.join(WORDMARK)):
        return [], []
    bgc = STY.rgb('background')
    face = [STY.rgb('accent-foreground'), STY.rgb('primary'), mix(STY.rgb('primary'), bgc, 0.3)]
    rows, i = [], 0
    for ln in WORDMARK:
        if not ln:
            rows.append('')
            i = 0
            continue
        t = i / (WORD_ROWS - 1)
        shadow = mix(STY.rgb('primary'), bgc, 0.5 + 0.2 * t)
        out = ''
        for part in re.findall(r'█+| +|[^█ ]+', ln):
            if part[0] == '█':
                out += STY.paint(part, rgb=gradient(face, t), bold=True)
            elif part[0] == ' ':
                out += part
            else:
                out += STY.paint(part, rgb=shadow)
        rows.append(out)
        i += 1
    return rows, [STY.paint(name.ljust(KEY_W), 'accent-foreground') + dim(text) for name, text in COMMANDS]


def pin(body, tail, height):
    """A column `height` rows tall with the closing rows `tail` on its last rows and the
    slack between it and the body."""
    return body + [''] * (height - len(body) - len(tail)) + tail


def level(columns):
    """Columns as (rows, closing rows) -> lists of rows, all the same length.

    Every column starts on the first row. Each is also stretched to end on the same row as
    the tallest column that is at most PIN_SLACK rows taller, so the tops, the rules and the
    bottoms are level. A column further behind than that is left short: a gap that large
    in the middle of a column reads as a hole, not as alignment."""
    natural = [len(stack(body, tail)) for body, tail in columns]
    out = []
    for (body, tail), mine in zip(columns, natural):
        target = max(h for h in natural if h - mine <= PIN_SLACK)
        col = pin(body, tail, target)
        out.append(col + [''] * (max(natural) - len(col)))
    return out


def side_by_side(columns, gaps):
    """Join (rows, width) columns of equal height; `gaps` are the blanks before each one."""
    out = []
    for i in range(len(columns[0][0])):
        line = ''
        for (rows, w), gap in zip(columns, gaps):
            line = pad(line + ' ' * gap + rows[i], vlen(line) + gap + w)
        out.append(line.rstrip())
    return out


def heat_room(width, with_art):
    """Columns left for the heatmap beside the panel (and the wordmark)."""
    return width - MARGIN - PANEL_W - HEAT_GAP - ((ART_W + ART_GAP) if with_art else 0)


def tiles_fit(room):
    return (room - LABEL_W) // (TILE_W + 1) >= MIN_TILES


def wide_enough(width):
    """True when the heatmap fits beside the panel; `status` only fetches it then."""
    return tiles_fit(heat_room(width, False))


def dashboard(status_data, samples, returns_data, runs, refs, binsize, width=None):
    """The panel, with the heatmap beside it when it fits and under it when not, and the
    wordmark to the left when there is room for all three."""
    width = width or term_width()
    info = status_parts(status_data, samples)
    art = art_parts()
    with_art = bool(art[0]) and tiles_fit(heat_room(width, True))
    margin = ' ' * MARGIN
    if not returns_data or not wide_enough(width):
        lines = stack(*info)
        if returns_data:
            lines += [''] + heat_lines(returns_data, runs, refs, binsize, min(width - MARGIN, 100))
        return '\n'.join((margin + ln).rstrip() for ln in lines)
    heat = heat_parts(returns_data, runs, refs, binsize, heat_room(width, with_art))
    parts = ([art] if with_art else []) + [info, heat]
    widths = ([ART_W] if with_art else []) + [PANEL_W, 0]
    gaps = [MARGIN] + ([ART_GAP] if with_art else []) + [HEAT_GAP]
    return '\n'.join(side_by_side(list(zip(level(parts), widths)), gaps))


def status_text(args=None, width=None, refs=(), always_returns=False, heat=None):
    """Status panel; with the returns heatmap beside it (wide), or below it (always_returns).

    heat, if given, caches the heatmap's data between calls: a dict with `every`
    (seconds), `at` and `data`. The heatmap reads every run's whole metrics file
    on the box, too heavy to repeat on each 5-second `watch` frame, and it only
    moves by a bin every few hours.
    """
    width = width or term_width()
    d = box_call(dict(mode='status', queue_runs=QUEUE_RUNS))
    samples = load_samples()
    rd = None
    if wide_enough(width) or always_returns:
        if heat is not None and heat.get('at') and time.time() - heat['at'] < heat['every']:
            rd = heat['data']
        else:
            runs = list(QUEUE_RUNS) + [r for r in refs if r not in QUEUE_RUNS]
            try:
                rd = box_call(dict(mode='returns', runs=runs, bin=HEAT_BIN))
                if not any(v.get('bins') for v in rd['runs'].values()):
                    rd = None
            except BoxError:
                rd = None
            if heat is not None:
                heat.update(at=time.time(), data=rd)
    text = dashboard(d, samples, rd, list(QUEUE_RUNS), list(refs), HEAT_BIN, width)
    for p in d['procs']:
        record_sample(samples, p['run'], d['now'], p['info'].get('step'))
    save_samples(samples)
    return text


def cmd_status(args):
    text = status_text(args)
    # on a terminal, a blank line keeps the wordmark off the prompt above it
    print('\n' + text if STY.on else text)


# --------------------------------------------------------------------------
# returns: heatmap panel
# --------------------------------------------------------------------------
def sparkline(vals):
    """One glyph per value, scaled to the series' own min..max (None -> space)."""
    real = [v for v in vals if v is not None]
    if not real:
        return ''
    lo, hi = min(real), max(real)
    n = len(SPARK) - 1
    return ''.join(' ' if v is None else SPARK[int(round(n * (v - lo) / (hi - lo))) if hi > lo else n // 2]
                   for v in vals)


def tile(top, bottom, t, is_ref=False, missing=False):
    """Two-line tile: line 1 the bin, line 2 the value, on a gradient background."""
    a, b = top.center(TILE_W), bottom.center(TILE_W)
    if not STY.on:
        return [a, b]
    bgc = STY.rgb('background')
    if missing:
        bg, fg = mix(STY.rgb('border'), bgc, 0.35), STY.rgb('muted-foreground')
    else:
        bg = gradient(STY.heat_stops(), t)
        if is_ref:
            bg = mix(bg, bgc, 0.55)
        # dark text only where the tile is bright enough to carry it
        luma = (0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]) / 255
        fg = bgc if luma >= 0.42 else STY.rgb('foreground') if luma >= 0.2 else STY.rgb('muted-foreground')
    return [STY.paint(a, bg=bg, rgb=fg, bold=True), STY.paint(b, bg=bg, rgb=fg)]


def scale_lines(lo, hi, fmt, width, label_w=LABEL_W):
    """`Scale` legend: value ticks above a smooth gradient strip, `low -> high` beside it."""
    ticks = [fmt % (lo + (hi - lo) * i / 4) for i in range(5)]
    line = [' '] * width
    for i, t in enumerate(ticks):
        start = round(i * (width - len(t)) / 4)
        line[start:start + len(t)] = t
    ramp = ' .:-=+*#%@'
    if STY.on:
        strip = ''.join(STY.paint(' ', bg=gradient(STY.heat_stops(), i / max(1, width - 1))) for i in range(width))
    else:
        strip = ''.join(ramp[int(i / max(1, width - 1) * (len(ramp) - 1))] for i in range(width))
    return [pad(STY.paint('Scale', 'accent-foreground'), label_w) + dim(''.join(line)),
            dim(pad('low %s high' % ARROW, label_w)) + strip]


def heat_lines(d, runs, refs, binsize, width):
    """The heatmap panel as a list of lines."""
    return stack(*heat_parts(d, runs, refs, binsize, width))


def heat_parts(d, runs, refs, binsize, width):
    """The heatmap panel as (rows, closing rows): the returns table, then the length
    table, kept apart so the dashboard can end the length table on the panel's last row."""
    res = d['runs']
    cols, notes = [], []
    for r in runs + [x for x in refs if x not in runs]:
        item = res.get(r, {})
        is_ref = r in refs and r not in runs
        if not item.get('dir'):
            notes.append('%s  %s' % (r, 'not on the box' if is_ref else 'not started'))
        elif not item.get('metrics') or not item.get('bins'):
            notes.append('%s  no episodes yet' % r)
        else:
            cols.append((r, r + ('*' if is_ref else ''), item, is_ref))
    width = max(width, LABEL_W + 3 * (TILE_W + 1))
    per_row = max(1, (width - LABEL_W) // (TILE_W + 1))
    unit = klabel(binsize)
    out = []
    if not cols:
        out += [split_row(title('Returns heatmap'), dim('per %s steps' % unit), width), thin_rule(width)]
        out += [dim(n) for n in notes] or [dim('(no run has data)')]
        return out, []
    live = [c for c in cols if not c[3]] or cols
    nbins = max(max(int(k) for k in c[2]['bins']) for c in live) + 1
    width = min(width, LABEL_W + max(nbins, 5) * (TILE_W + 1))      # no wider than the data needs
    per_row = max(1, (width - LABEL_W) // (TILE_W + 1))
    tables = []
    for which, name, fmt in (('ret', 'Returns heatmap', '%.2f'), ('len', 'Length heatmap', '%.0f')):
        def value(item, k):
            b = item['bins'].get(str(k))
            if not b:
                return None
            if which == 'ret':
                return b[1] / b[0]
            return b[3] / b[2] if b[2] else None
        grid = [[value(c[2], k) for k in range(nbins)] for c in cols]
        flat = [v for g in grid for v in g if v is not None]
        lo, hi = (min(flat), max(flat)) if flat else (0.0, 0.0)
        out = [split_row(title(name), dim('per %s steps' % unit), width), thin_rule(width)]
        for j, c in enumerate(cols):
            recent = c[2].get('tail_score' if which == 'ret' else 'tail_len')
            sub = ('ref ' if c[3] else '') + ('last %s' % (fmt % recent) if recent is not None else '')
            label1 = STY.paint(trunc(c[1], LABEL_W - 1), 'muted-foreground' if c[3] else 'accent-foreground')
            label2 = dim(trunc(sub, LABEL_W - 1))
            for ci, start in enumerate(range(0, nbins, per_row)):
                tiles = []
                for k in range(start, min(nbins, start + per_row)):
                    v = grid[j][k]
                    part = '~' if (k + 1) * binsize > c[2]['last'] + 2000 else ''
                    if v is None:
                        tiles.append(tile(str(k + 1), '-', 0, missing=True))
                    else:
                        tiles.append(tile(str(k + 1), fmt % v + part, (v - lo) / (hi - lo) if hi > lo else 0.5,
                                          c[3]))
                l1 = pad(label1 if ci == 0 else '', LABEL_W) + ' '.join(t[0] for t in tiles)
                l2 = pad(label2 if ci == 0 else '', LABEL_W) + ' '.join(t[1] for t in tiles)
                out += [l1, l2, '']
        out.pop()
        if which == 'ret' and notes:                 # runs with nothing to draw, named once
            out += [''] + [dim(n) for n in notes]
        out += [''] + scale_lines(lo, hi, fmt, min(width - LABEL_W, per_row * (TILE_W + 1) - 1))
        tables.append(out)
    return tables[0], tables[1]


def render_returns(d, runs, refs, binsize, width=None):
    return '\n'.join(heat_lines(d, runs, refs, binsize, min(width or term_width(), 100)))


def returns_text(args):
    refs = [r for r in args.ref.split(',') if r] if args.ref else []
    runs = args.runs or list(QUEUE_RUNS)
    every = runs + [r for r in refs if r not in runs]
    d = box_call(dict(mode='returns', runs=every, bin=args.bin))
    return render_returns(d, runs, refs, args.bin)


def cmd_returns(args):
    print(returns_text(args))


# --------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------
def mean_se(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, None
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, (var / n) ** 0.5


def score_rows(item, now=None):
    """Rows [run, worlds, n, score, life, ckpt, source] for one run entry from the box."""
    run = item['run']
    ev = item.get('score_event')
    halves = item.get('halves') or {}
    rows = []
    mtimes = [h['mtime'] for h in halves.values() if h.get('mtime')]
    ckpt = '-'
    if item.get('step') is not None and item.get('mtime') is not None and mtimes:
        ckpt = fmt_int(item['step']) if item['mtime'] <= min(mtimes) else '? (run still writing)'
    if halves:
        ach, lives, parts = [], [], []
        for key, lo in (('w0', 0), ('w30', 30)):
            h = halves.get(key)
            if not h:
                continue
            ach += h['ach']
            if h.get('life') is not None:
                lives.append(h['life'])
            seeds = h.get('seeds') or [lo, lo + h['planned'] - 1]
            parts.append('%d-%d' % (seeds[0], seeds[0] + len(h['ach']) - 1))
            if not h.get('done'):
                parts[-1] += ' (partial of %d)' % h['planned']
        m, se = mean_se(ach)
        rows.append([run, '+'.join(parts), len(ach),
                     '%.2f %s %.2f' % (m, PM, se) if se is not None else '%.2f' % m,
                     '%.0f' % (sum(lives) / len(lives)) if lives else '-', ckpt, 'rescore logs'])
    elif item.get('archive') and any(k in item['archive'] for k in ('w0', 'w30')):
        a = item['archive']
        parts, means, lives = [], [], []
        for key, label in (('w0', '0-29'), ('w30', '30-59')):
            if key in a:
                parts.append(label)
                means.append(a[key]['mean'])
                if a[key]['life']:
                    lives.append(a[key]['life'])
        m = sum(means) / len(means)
        rows.append([run, '+'.join(parts), '%d' % (30 * len(parts)),
                     '%.2f (no SE archived)' % m + (' halves ' + '/'.join('%.2f' % x for x in means)
                                                    if len(means) > 1 else ''),
                     '%.0f' % (sum(lives) / len(lives)) if lives else '-',
                     fmt_int(a.get('last_step')) + ' (final)' if a.get('last_step') else '-',
                     'archived_runs.txt'])
    elif item.get('eval_logs'):
        for h in item['eval_logs']:
            m, se = mean_se(h['ach'])
            seeds = h.get('seeds') or [0, len(h['ach']) - 1]
            rows.append([run, '%d-%d' % (seeds[0], seeds[1]), len(h['ach']),
                         '%.2f %s %.2f' % (m, PM, se) if se is not None else '%.2f' % m,
                         '%.0f' % h['life'] if h.get('life') else '-', '-', h['src']])
    if ev:
        rows.append([run, '', '', 'queue: ' + ev['detail'][:60], '', '', 'tele_status score event'])
    return rows


def render_scores(d, runs):
    out = [header_line('Test scores', 'mean %s SE over worlds' % PM), '']
    rows, notes = [], []
    for r in runs:
        item = d['runs'].get(r)
        if item is None or not item.get('dir'):
            if r in READ_RUNS:
                notes.append('%s: copied when %s passes 650k' % (r, r[:-len(READ_SUFFIX)]))
            else:
                notes.append('%s: not started' % r if r in QUEUE_RUNS else '%s: not on the box' % r)
            continue
        got = score_rows(item)
        if not got:
            notes.append('%s: no test score yet' % r)
        rows += got
    if rows:
        styled = [[STY.paint(str(r[0]), 'foreground', bold=True), dim(str(r[1])), dim(str(r[2])),
                   STY.paint(str(r[3]), 'primary', bold=True), str(r[4]), dim(str(r[5])), dim(str(r[6]))]
                  for r in rows]
        out.append(table(['run', 'worlds', 'n', 'score', 'life', 'ckpt step', 'source'], styled,
                         left=(0, 1, 3, 5, 6)))
    for n in notes:
        out.append('  ' + dim(n))
    out += ['', dim('ckpt step: last metrics step, shown only if the run finished before it was scored')]
    return '\n'.join(out)


def cmd_scores(args):
    runs = args.runs or (list(QUEUE_RUNS) + READ_RUNS + DEFAULT_REFS)
    d = box_call(dict(mode='scores', runs=runs))
    print(render_scores(d, runs))
    return d


# --------------------------------------------------------------------------
# log
# --------------------------------------------------------------------------
def cmd_log(args):
    d = box_call(dict(mode='log', run=args.run, n=args.n))
    if not d.get('path'):
        print('%s: no log yet (looked for %s)%s' % (
            args.run, ', '.join(d.get('tried', [])), '' if d.get('dir') else '; run dir does not exist'))
        return d
    print('== %s   %s, updated %s' % (d['path'], '%.1f MB' % (d['size'] / 1e6), fmt_ago(d['now'], d['mtime'])))
    for line in d['lines']:
        print(line)
    return d


# --------------------------------------------------------------------------
# watch
# --------------------------------------------------------------------------
def frame_text(text):
    """Cursor home, each line cleared to its end, then clear below: redraws without flicker."""
    return '\x1b[H' + ''.join(ln + '\x1b[K\n' for ln in text.split('\n')) + '\x1b[J'


def cmd_watch(args):
    ns = argparse.Namespace()
    tty = sys.stdout.isatty()
    if tty:
        sys.stdout.write('\x1b[2J')
    heat = dict(every=args.heat_every, at=0, data=None)
    try:
        while True:
            start = time.time()
            parts = [' ' * MARGIN + dim('watch every %ds %s heatmap every %ds %s Ctrl-C to stop' % (
                args.every, DOT, args.heat_every, DOT)), '']
            try:
                parts.append(status_text(ns, refs=DEFAULT_REFS, always_returns=True, heat=heat))
            except BoxError as e:
                parts.append('telemon: %s (retrying)' % e)
            text = '\n'.join(parts)
            sys.stdout.write(frame_text(text) if tty else text + '\n')
            sys.stdout.flush()
            time.sleep(max(0.0, args.every - (time.time() - start)))
    except KeyboardInterrupt:
        print()


# --------------------------------------------------------------------------
def run_name(s):
    if not RUN_RE.match(s):
        raise argparse.ArgumentTypeError('bad run name %r' % s)
    return s


def build_parser():
    ap = argparse.ArgumentParser(prog='telemon', description=__doc__.split('\n')[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--no-color', action='store_true',
                        help='plain output (also when NO_COLOR is set or stdout is not a terminal)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('status', parents=[common], help='queue, current run, step, rate, ETA, GPU/RAM/disk')
    p = sub.add_parser('returns', parents=[common], help='training episode return/length per step bin')
    p.add_argument('runs', nargs='*', type=run_name, help='default: the tele_L* runs')
    p.add_argument('--bin', type=int, default=DEFAULT_BIN)
    p.add_argument('--ref', default=','.join(DEFAULT_REFS), help='reference runs, comma separated')
    p = sub.add_parser('scores', parents=[common], help='60-world test scores')
    p.add_argument('runs', nargs='*', type=run_name)
    p = sub.add_parser('log', parents=[common], help='tail of a run log')
    p.add_argument('run', type=run_name)
    p.add_argument('-n', type=int, default=40)
    p = sub.add_parser('watch', parents=[common], help='repeat status + returns')
    p.add_argument('--every', type=int, default=5, help='seconds between frames (status)')
    p.add_argument('--heat-every', type=int, default=120,
                   help='seconds between returns-heatmap refreshes (it reads whole metrics files)')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup_output(args.no_color)
    if args.cmd == 'returns':
        for r in (args.ref.split(',') if args.ref else []):
            run_name(r)
        if args.bin < 1000:
            print('telemon: --bin must be at least 1000', file=sys.stderr)
            return 2
    try:
        dict(status=cmd_status, returns=cmd_returns, scores=cmd_scores, log=cmd_log,
             watch=cmd_watch)[args.cmd](args)
    except BoxError as e:
        print('telemon: %s' % e, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
