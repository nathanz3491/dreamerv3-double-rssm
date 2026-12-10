#!/bin/bash
# The known-goal manager experiment (docs/design-known-goals.md), from
# 2026-12-10: tele_L2_known, 1.1M steps, unattended, after the gated queue.
# The box copy is ~/run_known.sh; the code is this branch, copied to ~/vknown.
#  1. Waits until tele_L3_gated has finished training (or the gated queue
#     gave up or stopped), then for ~/train_guard.sh (no other training run,
#     RAM for one).
#  2. Trains as ~/run_gated.sh does, starting with CUDA graphs on (tele_L3_gated
#     runs with them; tele_L2_gated needed them off): a CUDA-graph error or two
#     deaths before the first metrics line move to the next flag set; a crash (139/134) or a stall
#     resumes from the last checkpoint, up to 3 times.
#  3. Scores the run on 60 worlds (~/score_run_b.sh, CPU), then runs the
#     readouts (tools/known_readout.py, tools/known_effects.py on the last
#     quarter, tools/mgr_readout.py against tele_L2_gated) into
#     ~/logdir/readout_known_*.log.
# Events go to ~/logdir/tele_status.txt (telemon).
STATUS=~/logdir/tele_status.txt
CODE=~/vknown
PY=~/envs/dv3b/bin/python
NAME=tele_L2_known
COMMON="--configs craftax size25m --env.craftax.survival none --seed 0
  --batch_size 8 --batch_length 128 --agent.imag_length 72
  --agent.imag_last 32 --agent.report False --agent.tele.levels 2
  --agent.tele.min_hold 2 --agent.tele.goals known --env.craftax.known_obs True"
STALL=2700
T="--xla_gpu_enable_triton_gemm=false"
FLAGS=("$T" "$T --xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT"
       "$T --xla_gpu_enable_command_buffer=")
FLAGNAME=("graphs on" "graphs FUSION,CUBLAS,CUBLASLT only" "graphs off")
SINCE=2026-12-09T16:06   # the gated queue's start: older events do not count

log() { echo "$(date +%Y-%m-%dT%H:%M:%S) $*" >> $STATUS; }
laststep() {
  tail -n 50 ~/logdir/$1/metrics.jsonl 2>/dev/null | grep -o '"step": *[0-9.]*' |
    tail -1 | grep -o '[0-9.]*$'
}
stale() {  # name start_epoch: no metrics change (or none at all) for STALL s
  local m=~/logdir/$1/metrics.jsonl t=$2
  [ -f $m ] && [ $(stat -c %Y $m) -gt $t ] && t=$(stat -c %Y $m)
  [ $(( $(date +%s) - t )) -gt $STALL ]
}
gated_done() {
  awk -v s=$SINCE '$1 >= s' $STATUS |
    grep -qE ' tele_L3_gated (done|gaveup) | queue stopped '
}

run() {  # name first_flag_set
  local name=$1 f=$2 tries=0 crashes=0 rc pid stalled mark s
  while [ $f -lt ${#FLAGS[@]} ]; do
    until ~/train_guard.sh 2>/dev/null; do sleep 120; done
    log $name start "flags: ${FLAGNAME[$f]}"
    mark=0; [ -f ~/logdir/$name.log ] && mark=$(wc -l < ~/logdir/$name.log)
    cd $CODE
    XLA_FLAGS="${FLAGS[$f]}" $PY -u dreamerv3/main.py --logdir ~/logdir/$name \
      $COMMON >> ~/logdir/$name.log 2>&1 < /dev/null &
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

log $NAME queued "known-goal manager experiment (~/run_known.sh, code ~/vknown): starts when tele_L3_gated has trained"
until gated_done; do sleep 300; done

if ! run $NAME 0; then
  log $NAME gaveup "training failed"
  exit 1
fi
log $NAME score "60-world scoring started"
~/score_run_b.sh $NAME $CODE none
log $NAME score "60-world scoring finished (~/logdir/rescore/$NAME.log, w30_$NAME.log)"
cd $CODE
~/safe_job.sh -m 8 $PY tools/known_readout.py $NAME > ~/logdir/readout_known_picks.log 2>&1
~/safe_job.sh -m 8 $PY tools/known_effects.py $NAME --chunks 275 \
  > ~/logdir/readout_known_effects.log 2>&1
~/safe_job.sh -m 8 env JAX_PLATFORMS=cpu $PY tools/mgr_readout.py tele_L2_gated $NAME \
  > ~/logdir/readout_known_mgr.log 2>&1
log queue done "$NAME trained, scored and read out (~/logdir/readout_known_*.log)"
