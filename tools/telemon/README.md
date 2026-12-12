# telemon

Read-only command-line monitor, run on the Windows PC, for DreamerV3-on-Craftax training runs on the shared GPU box (`ssh SummerSchool`). Python 3 standard library only, no installs.

Each command makes one `ssh -o BatchMode=yes -o ConnectTimeout=20 SummerSchool` call that pipes a small `python3` script to the box (under `nice`, `LC_ALL=C`). The script only reads files (`metrics.jsonl` is streamed line by line, so a few hundred MB is fine and a half-written last line is skipped), runs `ps` and `nvidia-smi`, and prints compact JSON; tables are formatted locally. It never starts, stops or writes anything on the box. `sshd` "Exceeded MaxStartups" refusals are retried twice. If the box is unreachable the command prints one line to stderr and exits 1.

## Run

It lives on `family/v-telescoper` (its default runs are that family's queue, `QUEUE_RUNS` in `telemon.py`). The checkout's folder (`D:\Development\mcAI\dv3-v-telescoper\tools\telemon`) is on the user PATH, and `telemon.cmd` runs `python telemon.py`, so from any terminal:

```
telemon status
telemon returns [RUN ...] [--bin 50000] [--ref tele_L2,tele_L3,tele_L1]
telemon scores [RUN ...]
telemon log RUN [-n 40]
telemon watch [--every 5] [--heat-every 120]
```

(`python telemon.py ...` from this folder does the same.)

- `status`: queue (last event per run from `~/logdir/tele_status.txt`; queued runs that have no events yet show "not started"), the `dreamerv3/main.py` process(es) training now with step, target (`run.steps` in `config.yaml`), steps/s and ETA, GPU util/memory with every GPU process and its owner, host RAM and disk free.
- `returns`: training episode return (`episode/score`) and length (`episode/length`) per step bin, one column per run at matched steps, plus the mean over the last 100k steps. Default runs: `base_ref_s1 base_d15 base_b16 base_50m` (the queue; name others explicitly); references (marked `*`) default to `tele_L1,abl_plain`, the settings every arm starts from and the stock plain agent. `~` marks a bin that is still filling. Missing runs and references are listed underneath, not errors.
- `scores`: 60-world test scores, mean and standard error over worlds, from the `rescore/` logs (`~/logdir/rescore/<run>.log` = worlds 0-29, `w30_<run>.log` = 30-59, written by `~/score_run.sh` through `tools/death_eval.py`); both halves are pooled when present. Falls back to the means in `~/logdir/archived_runs.txt` (no SE stored there) and to `*eval*.log` files. Default: the queue's runs, their 650k reads (`base_ref_s1_650k` and so on: the first checkpoint past 650k steps, copied and scored by `~/tele_650k.sh` while the run trains on) and the references.
- `log`: tail of `~/logdir/<run>.log` (the queue's launch output), falling back to `~/logdir/<run>/*.log`.
- `watch`: redraws `status` + `returns` every `--every` seconds (default 5) until Ctrl-C. The returns heatmap reads every run's whole `metrics.jsonl` on the box, so it is refetched only every `--heat-every` seconds (default 120) and reused in between; the status part (queue, step, rate, GPU, RAM, disk) is fresh on every frame.

Output is UTF-8 for Windows Terminal and falls back to ASCII (`+/-`, `-`) when the console encoding cannot print a character.

## Layout and colors

A dashboard laid out like the `mm` login banner, in the Meridian dark palette (24-bit ANSI). Up to three columns, one blank column in from the left edge:

- **Wordmark** (33 wide): `TELE` over `MON` in block lettering, amber faces fading downward with a thin drawn shadow, and under it the five commands with a few words each. Color only.
- **Panel** (50 wide): header `user@host` on the left (user amber, host cream), the box date and time right-aligned in muted, one thin rule under it. Then a fixed amber key column (Queue, Train, Step, Rate, ETA, Metrics, GPU, VRAM, Procs, RAM, Disk) and cream values, one line each. A thin one-line palette strip closes it.
- **Heatmap**: the returns table, then the length table (see `returns` below).
- The columns start on the same row and end on the same row: the command list, the palette strip and the length table are each moved down to the last row, with the slack above them. So the titles, the rules and the bottoms are level. A column more than 6 rows shorter than the others is left short instead, because a gap that large reads as a hole (`watch` with reference runs makes the heatmap about twice as tall as the panel).
- What fits decides the layout. From 136 columns: all three. From 100: panel and heatmap. Narrower: `status` shows only the panel, and `watch` stacks the heatmap under it. The heatmap goes beside the panel only if five tiles fit in a row; `status` makes its extra read-only call for it only then.
- Bars are thin and 14 cells wide: a heavy line in the fill color over the same line in the border color, moving in half cells and never empty above zero, then the value (`24.9 / 31.8 GB`), then the percent right-aligned in the bar's color. Run progress is green; GPU, VRAM, RAM and disk are green under 60%, amber up to 85%, red above.
- Queue rows are compact (`tele_L3  stopped * 14m ago`), the event colored by type (queued muted, start/retry primary, done green, fail/stalled/stopped red, score lilac).
- `returns` is a heatmap panel (`Returns heatmap`, then `Length heatmap`, with `per 100k steps` right-aligned): one group per run with a two-line label (name, then a muted `last 100k` value or `ref ...`) and two-line tiles (bin number, value) on a border, green, amber, orange gradient; references are dimmer. Tile text is dark on bright tiles, cream on dim ones and muted on the darkest, so it stays readable. Runs with nothing to draw are named once, under the returns tiles. A `Scale` legend (value ticks over a smooth gradient strip, `low -> high`) closes each table. `~` marks a bin that is still filling.
- `watch` redraws in place (cursor home, clear to end of line and screen) without flicker.
- The colors are read at startup from the `.dark { ... }` block of the tokens CSS at `$TELEMON_TOKENS` (default `C:\Users\64887\design-system\.meridian\data-grid\styles\meridian-tokens.css`). Only if that file is missing does telemon use the built-in copy (`FALLBACK_TOKENS`, a copy of those dark values).
- No color (plain text, no palette strip or wordmark, no escape codes) when `--no-color` is given, when `NO_COLOR` is set, or when stdout is not a terminal. Glyphs fall back to ASCII (`#`/`.` bars, `-` rules) when the console encoding cannot print them; an encoding that has the bar's line but not its half cell (GBK) gets a whole cell there.
- On Windows, telemon enables VT processing on the console (`SetConsoleMode`) and switches a real console's stdout to UTF-8.

## Test

```
python -m unittest
```

Pure-python fixtures; the box script is exec'd locally against a temporary log directory (`TELEMON_LOGDIR` is the only test hook), so no ssh is needed.

## Why it works the way it does

- `metrics.jsonl` lines carry no wall-clock time, so steps/second cannot be read from the file. `status` stores `(box time, step)` samples in `%LOCALAPPDATA%\telemon\samples.json` and uses the oldest one inside the last 30 minutes (`watch` builds these up by itself). The first call falls back to the average since the queue's `start`/`retry` event, labelled "rough" (a resumed run makes it too high).
- `death_eval` does not record which checkpoint it scored. `scores` shows the run's last metrics step as "ckpt step" only when `metrics.jsonl` stopped being written before the score log did; otherwise it prints `?`.
- A 30-world test score moves by about +/-0.55 between world sets, so gaps under about 1.1 between two single runs are not evidence.
- Env vars: `TELEMON_HOST` (ssh host, default `SummerSchool`), `TELEMON_CACHE` (samples file), `TELEMON_TOKENS` (tokens CSS), `NO_COLOR`.
- From 2026-12-12 the box queue is `~/run_base.sh` stage 1, the baseline search on `main` (`docs/baseline-search.md` and `tools/box/run_base.sh` on branch `baseline/tele-l1-search`): `base_ref_s1`, `base_d15`, `base_b16`, `base_50m`, each `tele_L1` with one change, in that order; `QUEUE_RUNS` lists them. Same events as the gated queue (`check`, `gaveup`), plus `queued` with each arm's flags.
- From 2026-12-10 `~/run_known.sh` (`tools/box/run_known.sh`) follows the gated queue below with `tele_L2_known`, the known-goal manager diagnostic (`docs/design-known-goals.md`), once `tele_L3_gated` has trained; it has no 650k read.
- From 2026-12-09 the box queue is `~/run_gated.sh` (`tools/box/run_gated.sh` in this branch): `tele_L2_gated` then `tele_L3_gated`, the gated-goals design (`docs/design-gated-goals.md`); `QUEUE_RUNS` in `telemon.py` lists them in that order. Its events add `check` (the unit tests, the GPU smoke runs and `tools/hold_check.py` before training) and `gaveup` (a run that failed after every retry and flag fallback); `start` details name the CUDA-graph flags. The depth queue before it (`~/run_tele5.sh` and earlier) trained `tele_L3`, `tele_L1` (the plain agent with the same settings), `tele_L4` and `tele_L2`; name them explicitly now. Other runs are shown when they have queue events or a training process.
