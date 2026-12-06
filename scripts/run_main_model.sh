#!/bin/zsh
# Full run of the main model (gamma = 1, joint written likelihood) on the five tasks, with the request-free
# ablations fitted_gamma and no_behaviour_as_prior. VLM_THINKING (default 1) picks the setting; thinking runs write
# to outputs/models/<model>-thinking/. Total concurrency 32: baker1 alone at 19, the other four tasks one after
# another at 13. Each command is tried up to three times under one run name, so a retry resumes it (the reply cache
# answers the requests the failed try finished). RUN names the batch (default main-<date and time>); give an
# interrupted batch's RUN again to resume it. With thinking on, each finished task is written into
# docs/VLM-BToM_实验结果.md (sections 1.2 and 2.6).
# Usage: zsh scripts/run_main_model.sh   (PYTHON overrides the interpreter; logs go to outputs/logs/)
cd "${0:A:h}/.."
export PYTHONPATH=src VLM_THINKING=${VLM_THINKING:-1}
PY=${PYTHON:-python3}
RUN=${RUN:-main-$(date '+%Y-%m-%d-%H%M%S')}
echo "Batch $RUN. To resume it, run again with RUN=$RUN"
mkdir -p outputs/logs
attempt() {  # attempt <label> <command...>: up to three tries, a minute apart
  local label=$1; shift
  for n in 1 2 3; do
    "$@" && return 0
    echo "[$(date '+%H:%M:%S')] !!! $label failed (try $n of 3)"
    sleep 60
  done
  return 1
}
one() {
  local task=$1 conc=$2
  echo "[$(date '+%H:%M:%S')] === $task readings start (concurrency $conc)"
  attempt "$task run_task" env VLM_CONCURRENCY=$conc $PY -m vlmbtom.commands.run_task "$task" --skip-baseline --run "$RUN-$task-readings" || { echo "[$(date '+%H:%M:%S')] !!! $task GAVE UP at run_task"; return 1; }
  echo "[$(date '+%H:%M:%S')] === $task inference start"
  attempt "$task inference" env VLM_CONCURRENCY=$conc $PY -m vlmbtom.commands.infer_mental_states "$task" --ablations fitted_gamma no_behaviour_as_prior --run "$RUN-$task-inference" || { echo "[$(date '+%H:%M:%S')] !!! $task GAVE UP at inference"; return 1; }
  if [[ $VLM_THINKING == 1 ]]; then $PY scripts/write_thinking_results.py && echo "[$(date '+%H:%M:%S')] === $task written to the results document"; fi
  echo "[$(date '+%H:%M:%S')] === $task done"
}
one baker1 19 > outputs/logs/main_model_baker1.log 2>&1 &
( for task in aboody1 aboody2 wu1 wu2; do one $task 13; done ) > outputs/logs/main_model_rest.log 2>&1 &
wait
echo "[$(date '+%H:%M:%S')] === main model run finished"
