#!/bin/bash
# The baseline search queue (docs/baseline-search.md), from 2026-12-12: trains
# plain DreamerV3 from `main` at tele_L1's settings with one change per arm,
# 1.1M steps each, unattended. The box copy is ~/run_base.sh; the code is
# `main` (this branch), copied to ~/vbase.
#
#   setsid nohup ~/run_base.sh STAGE "name|extra flags" ... < /dev/null &
#
# Each arm is tele_L1's flags ($COMMON) followed by its own; later flags win.
#  1. Checks before training; any failure stops the queue: a 1,500-step GPU
#     smoke run at tele_L1's shape (tiny model), then resumed from its
#     checkpoint to 2,000 steps.
#  2. Trains each arm as ~/run_gated.sh did: a CUDA-graph error, or dying
#     twice before the first metrics line, moves the arm to the next XLA flag
#     set; a crash (exit 139/134) or stall after training started resumes
#     from the last checkpoint, up to 3 times; an arm that still fails is
#     logged "gaveup" and the queue moves on. Each finished arm is scored on
#     60 worlds (~/score_run_b.sh, CPU), and ~/tele_650k.sh copies and scores
#     each arm's first checkpoint past 650k.
# Events go to ~/logdir/tele_status.txt (telemon).
STATUS=~/logdir/tele_status.txt
CODE=~/vbase
PY=~/envs/dv3b/bin/python
STAGE=${1:?usage: run_base.sh STAGE "name|flags" ...}; shift
[ $# -gt 0 ] || { echo "no arms given" >&2; exit 1; }
COMMON="--configs craftax size25m --env.craftax.survival none --seed 0
  --batch_size 8 --batch_length 128 --agent.imag_length 72
  --agent.imag_last 32 --agent.report False"
STALL=2700
T="--xla_gpu_enable_triton_gemm=false"
FLAGS=("$T" "$T --xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT"
       "$T --xla_gpu_enable_command_buffer=")
FLAGNAME=("graphs on" "graphs FUSION,CUBLAS,CUBLASLT only" "graphs off")

log() { echo "$(date +%Y-%m-%dT%H:%M:%S) $*" >> $STATUS; }
stop() { log queue stopped "$*"; exit 1; }
laststep() {
  tail -n 50 ~/logdir/$1/metrics.jsonl 2>/dev/null | grep -o '"step": *[0-9.]*' |
    tail -1 | grep -o '[0-9.]*$'
}
stale() {  # name start_epoch: no metrics change (or none at all) for STALL s
  local m=~/logdir/$1/metrics.jsonl t=$2
  [ -f $m ] && [ $(stat -c %Y $m) -gt $t ] && t=$(stat -c %Y $m)
  [ $(( $(date +%s) - t )) -gt $STALL ]
}

run() {  # name "extra flags"
  local name=$1 extra=$2 f=0 tries=0 crashes=0 rc pid stalled mark s t0
  while [ $f -lt ${#FLAGS[@]} ]; do
    until ~/train_guard.sh 2>/dev/null; do sleep 120; done
    log $name start "flags: ${FLAGNAME[$f]}"
    mark=0; [ -f ~/logdir/$name.log ] && mark=$(wc -l < ~/logdir/$name.log)
    cd $CODE
    XLA_FLAGS="${FLAGS[$f]}" $PY -u dreamerv3/main.py --logdir ~/logdir/$name $COMMON \
      $extra >> ~/logdir/$name.log 2>&1 < /dev/null &
    pid=$! stalled=0 t0=$(date +%s)
    while kill -0 $pid 2>/dev/null; do
      sleep 300
      if stale $name $t0; then
        log $name stall "no metrics for $((STALL / 60)) min at step $(laststep $name)"
        kill $pid; sleep 30; kill -9 $pid 2>/dev/null; stalled=1
      fi
    done
    wait $pid; rc=$?
    s=$(laststep $name)
    if [ $rc -eq 0 ] && [ $stalled -eq 0 ]; then
      log $name done "step $s"
      return 0
    fi
    log $name fail "exit $rc at step ${s:-0} (flags: ${FLAGNAME[$f]})"
    [ -z "$s" ] && tries=$((tries + 1))
    if tail -n +$((mark + 1)) ~/logdir/$name.log | grep -q 'CUDA graph' || [ $tries -ge 2 ]; then
      f=$((f + 1)); tries=0
      [ $f -lt ${#FLAGS[@]} ] && log $name retry "with flags: ${FLAGNAME[$f]}"
      continue
    fi
    [ -z "$s" ] && { log $name retry "same flags (death before training $tries of 2)"; continue; }
    case $rc in 139|134) ;; *) [ $stalled -eq 1 ] || return 1 ;; esac
    crashes=$((crashes + 1))
    [ $crashes -le 3 ] || return 1
    log $name retry "resume after exit $rc (crash $crashes of 3)"
  done
  return 1
}

score() {  # name, in the background
  local name=$1
  log $name score "60-world scoring started"
  ~/score_run_b.sh $name $CODE none
  log $name score "60-world scoring finished (~/logdir/rescore/$name.log, w30_$name.log)"
}

smoke() {  # a tiny run at tele_L1's shape on the GPU, resumed once
  local name=base_smoke steps
  rm -rf ~/logdir/$name ~/logdir/$name.log
  for steps in 1500 2000; do
    until ~/train_guard.sh 2>/dev/null; do sleep 120; done
    (cd $CODE && XLA_FLAGS="$T" timeout 2400 $PY -u dreamerv3/main.py \
      --logdir ~/logdir/$name --configs craftax size1m --env.craftax.survival none \
      --batch_size 4 --batch_length 128 --agent.imag_length 72 --agent.imag_last 16 \
      --agent.report False --run.steps $steps --run.log_every 20 \
      --run.save_every 500 --jax.prealloc False >> ~/logdir/$name.log 2>&1 < /dev/null) ||
      { log queue check "smoke failed at $steps steps (~/logdir/$name.log)"; return 1; }
  done
  log queue check "smoke ok: trained to $(laststep $name) steps and resumed"
}

names=""
for arm in "$@"; do names="$names ${arm%%|*}"; done
log queue code "baseline search stage $STAGE (~/run_base.sh, code ~/vbase):$names"

smoke || stop "smoke run failed; no arm started"
CODE=$CODE ~/tele_650k.sh $$ $names &

for arm in "$@"; do
  name=${arm%%|*}; extra=${arm#*|}
  [ "$extra" = "$arm" ] && extra=""
  log $name queued "flags on top of tele_L1's: ${extra:-none}"
done
for arm in "$@"; do
  name=${arm%%|*}; extra=${arm#*|}
  [ "$extra" = "$arm" ] && extra=""
  if run $name "$extra"; then
    score $name &
  else
    log $name gaveup "no flag set or resume got it to 1.1M"
  fi
done
wait
log queue done "stage $STAGE trained and scored:$names"
