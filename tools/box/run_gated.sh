#!/bin/bash
# The gated-goals queue (docs/design-gated-goals.md), from 2026-12-09:
# tele_L2_gated, then tele_L3_gated, 1.1M steps each, unattended. The box copy
# is ~/run_gated.sh; the code is this branch, copied to ~/vgated.
#  1. Waits for the nudge test on tele_L2_650k (~/logdir/nudge650_run.done).
#     If it finds A5 failing there (the free-hit credit raises score), the
#     hold would remove useful credit: the queue stops before training.
#  2. Checks before training; any failure stops the queue:
#     - the unit tests (CPU, safe_job);
#     - tools/hold_check.py on tele_L2 with --hold 2 must fail: the check can
#       see the one-step hits the hold removes;
#     - a 3,000-step GPU smoke run of each depth (tiny model), then resumed
#       from its checkpoint to 3,500 steps (crash recovery reloads the gated
#       agent's state), then tools/hold_check.py on it: no hit before the
#       hold, gate 1's metrics present.
#  3. Trains each run as ~/run_tele5.sh did: a CUDA-graph error, or dying twice
#     before the first metrics line, moves the run to the next XLA flag set;
#     a crash (exit 139/134) or stall after training started resumes from the
#     last checkpoint, up to 3 times; a run that still fails is logged as
#     "gaveup" and the queue moves on. Each finished run is scored on 60
#     worlds (~/score_run_b.sh, CPU), and ~/tele_650k.sh copies and scores
#     each run's first checkpoint past 650k.
# Events go to ~/logdir/tele_status.txt (telemon).
STATUS=~/logdir/tele_status.txt
CODE=~/vgated
PY=~/envs/dv3b/bin/python
NUDGE_DONE=~/logdir/nudge650_run.done
NUDGE=~/logdir/nudge_tele_L2_650k.json
GATES="--agent.tele.code_gate rate --agent.tele.min_hold 2"
COMMON="--configs craftax size25m --env.craftax.survival none --seed 0
  --batch_size 8 --batch_length 128 --agent.imag_length 72
  --agent.imag_last 32 --agent.report False $GATES"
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

run() {  # name levels first_flag_set
  local name=$1 levels=$2 f=$3 tries=0 crashes=0 rc pid stalled mark s
  while [ $f -lt ${#FLAGS[@]} ]; do
    until ~/train_guard.sh 2>/dev/null; do sleep 120; done
    log $name start "flags: ${FLAGNAME[$f]}"
    mark=0; [ -f ~/logdir/$name.log ] && mark=$(wc -l < ~/logdir/$name.log)
    cd $CODE
    XLA_FLAGS="${FLAGS[$f]}" $PY -u dreamerv3/main.py --logdir ~/logdir/$name $COMMON \
      --agent.tele.levels $levels >> ~/logdir/$name.log 2>&1 < /dev/null &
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

smoke() {  # levels: a tiny gated run on the GPU, resumed once, then checked
  local name=gated_smoke_L$1 steps
  rm -rf ~/logdir/$name ~/logdir/$name.log
  for steps in 3000 3500; do
    until ~/train_guard.sh 2>/dev/null; do sleep 120; done
    (cd $CODE && XLA_FLAGS="$T" timeout 2400 $PY -u dreamerv3/main.py \
      --logdir ~/logdir/$name --configs craftax size1m --env.craftax.survival none \
      --agent.tele.levels $1 $GATES --batch_size 4 --batch_length 64 \
      --agent.imag_length 16 --agent.imag_last 8 --run.steps $steps \
      --run.log_every 20 --run.save_every 20 --agent.report False \
      --jax.prealloc False >> ~/logdir/$name.log 2>&1 < /dev/null) ||
      { log queue check "smoke L$1 failed at $steps steps (~/logdir/$name.log)"; return 1; }
  done
  # save_every counts seconds: every 20 s puts the replay on disk to check.
  (cd $CODE && ~/safe_job.sh -m 4 $PY tools/hold_check.py ~/logdir/$name --min-hits 1 \
    >> ~/logdir/$name.log 2>&1) ||
    { log queue check "hold_check failed on the L$1 smoke (~/logdir/$name.log)"; return 1; }
  log queue check "smoke L$1 ok: $(grep -E '^  level' ~/logdir/$name.log | tr -s ' ' | paste -sd ';')"
}

log queue code "gated queue (~/run_gated.sh, code ~/vgated): waits for the 650k nudge test, checks, then tele_L2_gated -> tele_L3_gated"

until [ -f $NUDGE_DONE ]; do sleep 120; done
a5=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('a5'))" $NUDGE 2>/dev/null)
log queue check "nudge test on tele_L2_650k: A5 ${a5:-no result}"
[ "$a5" = fails ] && stop "A5 fails at tele_L2_650k: the hold would remove useful credit; not training"

(cd $CODE && ~/safe_job.sh -m 8 env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= $PY -m pytest -q \
  dreamerv3/test_gated_goals.py dreamerv3/test_telescoper_step.py \
  > ~/logdir/gated_tests.log 2>&1) || stop "unit tests failed (~/logdir/gated_tests.log)"
log queue check "unit tests passed: $(grep -E 'passed|failed' ~/logdir/gated_tests.log | tail -1)"

(cd $CODE && ~/safe_job.sh -m 4 $PY tools/hold_check.py ~/logdir/tele_L2 --hold 2 \
  > ~/logdir/gated_check_tele_L2.log 2>&1)
# Exit 3 is a failed check; a crash exits 1 and must not count as one.
[ $? -eq 3 ] || stop "hold_check did not flag tele_L2's one-step hits (~/logdir/gated_check_tele_L2.log)"
log queue check "hold_check flags ungated tele_L2: $(grep -E '^  level 2' ~/logdir/gated_check_tele_L2.log | tr -s ' ')"

smoke 2 || stop "checks failed; not training"
smoke 3 || stop "checks failed; not training"
log queue check "all checks passed; training"

CODE=$CODE ~/tele_650k.sh $$ tele_L2_gated tele_L3_gated >> ~/logdir/tele_650k_gated.out 2>&1 &
for spec in "tele_L2_gated 2" "tele_L3_gated 3"; do
  set -- $spec
  if run $1 $2 0; then
    score $1 &
  else
    log $1 gaveup "training failed; moving on to the next run"
  fi
done
wait
log queue done "all runs trained and scored"
