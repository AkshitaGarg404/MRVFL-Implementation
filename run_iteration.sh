#!/usr/bin/env bash
# One replication iteration on FashionMNIST (see docs/PROGRESS.md).
#
#   bash run_iteration.sh iter01            # Mamba scheduler + Figs. 8, 9, 11, 12, 13
#   FIG10=1 bash run_iteration.sh iter05    # also train LSTM/Transformer and run Fig. 10
#
# Everything goes to results/runs/<iter>/ (CSVs, PNGs, logs, report.md).
# Re-running the same command resumes: finished runs (CSV exists) are skipped.
# Extra overrides for this iteration: EXTRA="KEY=VALUE KEY=VALUE" bash run_iteration.sh ...
#
# Speed-ups (both recorded in results/runs/<iter>/reused.txt):
#   REUSE_FROM=iter00   copy every non-MR-VFL CSV of the figures in REUSE_FIGS (default
#                       "fig8 fig9 fig12") from that iteration; use only when this
#                       iteration's changes cannot affect those methods.
#   SCHED_FROM=iter00   reuse that iteration's trained Mamba scheduler (no retraining).
#   FIGS="fig8"         run only these figures (default "fig8 fig9 fig12"); the Mamba scheduler is
#                       trained only when fig9 or fig12 is among them. Other figures' results can be
#                       copied in by hand and must be listed in reused.txt.
set -u
ITER=$1
PY=${PY:-python}   # set PY=/path/to/python to use a specific environment
WORKERS=${WORKERS:-3}
R=results/runs/$ITER
mkdir -p "$R/logs" "$R/scheduler"
SET="RESULTS_DIR=./$R SCHEDULER_CHECKPOINT=./$R/scheduler/mamba_fmnist.pt FIGURE_DATASETS=fmnist SEEDS=0,1,2 SKIP_EXISTING_RESULTS=true ${EXTRA:-}"
git rev-parse --short HEAD > "$R/commit.txt" 2>/dev/null
git status --short -- mrvfl experiments mrvfl.env > "$R/uncommitted_changes.txt" 2>/dev/null

clear_locks() { find "$R" -name "*.lock" -delete; }

if [ -n "${REUSE_FROM:-}" ]; then
  for fig in ${REUSE_FIGS:-fig8 fig9 fig12}; do
    mkdir -p "$R/$fig"
    for f in results/runs/$REUSE_FROM/$fig/*.csv; do
      case "$(basename "$f")" in *mrvfl*) continue ;; esac
      [ -f "$R/$fig/$(basename "$f")" ] || cp "$f" "$R/$fig/"
    done
  done
  echo "non-MR-VFL runs of ${REUSE_FIGS:-fig8 fig9 fig12} copied from $REUSE_FROM" >> "$R/reused.txt"
fi
if [ -n "${SCHED_FROM:-}" ] && [ ! -f "$R/scheduler/mamba_fmnist.pt" ]; then
  cp results/runs/$SCHED_FROM/scheduler/mamba_fmnist* "$R/scheduler/"
  echo "Mamba scheduler copied from $SCHED_FROM (not retrained)" >> "$R/reused.txt"
fi

train() {   # $1 = encoder
  local ck=./$R/scheduler/$1_fmnist.pt
  [ -f "$ck" ] && return
  $PY -u experiments/train_scheduler.py --set $SET SCHED_ENCODER=$1 SCHEDULER_CHECKPOINT=$ck \
      > "$R/logs/train_$1.log" 2>&1
}

worker() {  # $1 = worker id, rest = figures
  local id=$1; shift
  for fig in "$@"; do
    $PY -u experiments/figures.py "$fig" --set $SET >> "$R/logs/worker$id.log" 2>&1
  done
}

FIGS=${FIGS:-fig8 fig9 fig12}
NEED_SCHED=0
case " $FIGS " in *" fig9 "*|*" fig12 "*) NEED_SCHED=1 ;; esac

echo "[$(date +%H:%M)] $ITER phase A: $FIGS (non-MR-VFL runs)$([ $NEED_SCHED = 1 ] && echo ' + train Mamba')"
clear_locks
[ $NEED_SCHED = 1 ] && train mamba &
for i in $(seq 1 "$WORKERS"); do worker "$i" $FIGS & done
wait

if [ $NEED_SCHED = 1 ]; then
  echo "[$(date +%H:%M)] $ITER phase B: MR-VFL runs"
  clear_locks
  for i in $(seq 1 "$WORKERS"); do worker "$i" $(echo $FIGS | tr ' ' '\n' | grep -v fig8) & done
  wait
fi

if [ "${FIG10:-0}" = "1" ]; then
  echo "[$(date +%H:%M)] $ITER phase C: LSTM / Transformer schedulers + Fig. 10"
  train lstm & train transformer & wait
  $PY -u experiments/fig10_decision_models.py --set $SET > "$R/logs/fig10.log" 2>&1
fi

$PY experiments/report.py "$R" > "$R/logs/report.log" 2>&1
echo "[$(date +%H:%M)] $ITER done: $(tail -1 "$R/logs/report.log")"
