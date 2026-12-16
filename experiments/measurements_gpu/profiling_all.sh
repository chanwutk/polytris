#!/usr/bin/env bash
# Profile every dataset in turn, unattended: for each sweep config, profiling.main (the timed runs), then
# profiling.evaluate and profiling.aggregate (never overlapping a timed run).  Run on ace's host inside tmux, so it
# outlives the SSH session:
#
#   tmux new -d -s profiling '<checkout>/experiments/measurements_gpu/profiling_all.sh <checkout>'
#
# Each step runs in a throwaway polyis-polyis container on GPU 0, pinned to GPU 0's NUMA node's CPUs, with
# the checkout at /polyis, the data and cache
# read-only, and only <data>/polyis-data/profiling (the sweeps' output_root) and a scratch log directory writable.
# Every sweep resumes (finished configurations are skipped), so rerunning this script continues where it stopped.
# A failed step is logged with its exit code and the next one still runs; at the end the failed steps are listed and the
# script exits 1.  Progress: <data>/polyis-data/profiling/logs/<config dir name>/.
#
# CONFIG_DIR (default experiments/configs/profiling, the validation sweeps) picks the sweep configs; the test-split
# runs of the validation Pareto configurations use CONFIG_DIR=experiments/configs/profiling-test (written by
# experiments/tools/profiling/make_test_configs.py; their output_root is inside the same writable directory).
#
# GPU and CPUSET (defaults: ace's GPU 0 and its NUMA node 0's CPUs) pick the GPU and the CPUs every step runs on.
# Two drivers can run at once on different datasets, one per NUMA node (e.g. GPU 0 with 0-19,40-59 and GPU 4 with
# 20-39,60-79), each with its own LOG_NAME; every dataset keeps its own output directory.
# Unpinned, the kernel may place a run on the other node, which made decode up to ~30% slower (varying run to run).
# The pinning is `taskset` inside the container: ace's docker is rootless on cgroup v2, which silently ignores
# --cpuset-cpus and --cpuset-mems.  Memory is not bound; Linux allocates a page on the node of the CPU that first touches
# it, so it stays on the same node.  Before any step, a pinned container must report exactly CPUSET, or the script stops.
set -uo pipefail

checkout=${1:?usage: profiling_all.sh <checkout path> [datasets...]}
shift
# caldot1-y05 first: its first configurations give the measured per-run time and startup overhead.
if (( $# > 0 )); then
  datasets=("$@")
else
  datasets=(caldot1-y05 caldot2-y05 ams-y05 jnc0 jnc2 jnc6 jnc7)
fi
configs=${CONFIG_DIR:-experiments/configs/profiling}
# The GPU and its NUMA node's CPUs (`nvidia-smi topo -m`), as the kernel writes a CPU list (ranges, ascending).
gpu=${GPU:-0}
cpuset=${CPUSET:-0-19,40-59}
data=${DATA_ROOT:-/data/cwkt/data}
out=$data/polyis-data/profiling
# One log directory per config directory, so validation and test logs never interleave.  LOG_NAME (default: the
# config directory's name) separates the logs of drivers running at the same time, e.g. one per NUMA node.
logs=$out/logs/${LOG_NAME:-${configs##*/}}
mkdir -p "$logs" "$data/profiling-script-logs"

# A line in driver.log, echoed to the terminal too.
log() { echo "$*" | tee -a "$logs/driver.log"; }
log "== $(date -Is) GPU $gpu, CPUs $cpuset (taskset; memory follows first touch)"

# The pinning must take effect, not only be requested: check it in a container before any timed run.
pinned=$(docker run --rm polyis-polyis taskset -c "$cpuset" grep Cpus_allowed_list /proc/self/status \
  | grep Cpus_allowed_list | awk '{print $2}')
if [[ "$pinned" != "$cpuset" ]]; then
  log "== $(date -Is) pinning failed: a pinned container runs on CPUs '$pinned', not $cpuset; nothing was run"
  exit 2
fi

# One step in a throwaway container; tetris's script loggers write under /polyis-cache/LOGS, so that is scratch.
step() {
  docker run --rm --gpus device="$gpu" --shm-size 64g --network host -w /polyis \
    -e POLYIS_DATA=/polyis-data -e POLYIS_CACHE=/polyis-cache \
    -v "$checkout:/polyis" -v "$data/polyis-data:/polyis-data:ro" -v "$out:/polyis-data/profiling" \
    -v "$data/polyis-cache:/polyis-cache:ro" -v "$data/profiling-script-logs:/polyis-cache/LOGS" \
    -v "$HOME/.gurobi/gurobi.lic:/opt/gurobi/gurobi.lic:ro" polyis-polyis taskset -c "$cpuset" "$@"
}

failed=()
for d in "${datasets[@]}"; do
  config=$configs/$d.yaml
  for cmd in "profiling.main --config $config" "profiling.evaluate --config $config --procs 16" \
             "profiling.aggregate --config $config"; do
    log "== $(date -Is) $d: python -m $cmd"
    step python -m $cmd >> "$logs/$d.log" 2>&1
    # Read the step's status at once: any later command, even the $(date) in the next line, replaces $?.
    rc=$?
    log "   $(date -Is) exit $rc"
    (( rc == 0 )) || failed+=("$d: python -m $cmd (exit $rc)")
  done
done
log "== $(date -Is) all datasets done"
if (( ${#failed[@]} > 0 )); then
  log "== ${#failed[@]} steps failed:"
  for f in "${failed[@]}"; do
    log "   $f"
  done
  exit 1
fi
