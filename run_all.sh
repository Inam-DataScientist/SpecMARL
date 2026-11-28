#!/usr/bin/env bash
# Full reproduction pipeline (Linux, 1+ GPU or CPU-only with DEVICE=cpu).
#   DATA=/path/to/Data bash run_all.sh            # everything
#   QUICK=1 DATA=... bash run_all.sh              # reduced budget for a first pass (~1/4 of the time)
#   STAGES="rl eval tables" DATA=... bash run_all.sh
# Parallel training jobs: JOBS (default 6; the simulator is CPU-bound, the nets are tiny).
set -euo pipefail
cd "$(dirname "$0")"
DATA=${DATA:?set DATA to the folder containing nl2ltl/ and simulation/}
DS=$DATA/nl2ltl/datasets
if [[ ! -d "$DS" ]]; then
  echo "ERROR: $DS not found. DATA must be the folder that CONTAINS nl2ltl/ and simulation/ (unzipped Data.zip)."
  echo "Try: find / -type d -name datasets -path '*nl2ltl*' 2>/dev/null"
  exit 1
fi
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}; [[ "$NGPU" -ge 1 ]] || NGPU=1
# DEVICE=cpu trains on CPU (the nets are tiny; avoids per-GPU process limits of shared/virtualised GPUs)
if [[ "${DEVICE:-gpu}" == "cpu" ]]; then JOBENV="CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2"
else JOBENV="CUDA_VISIBLE_DEVICES=\$((RANDOM % $NGPU))"; fi
JOBS=${JOBS:-6}
STAGES=${STAGES:-"check nl2ltl rl comfort eval robust sumo tables"}
if [[ "${QUICK:-0}" == "1" ]]; then ITERS=150; SEEDS="0 1 2"; E2E_SEEDS="0"; SCALE_SEEDS="0"; EPIS=100; else ITERS=500; SEEDS="0 1 2 3 4"; E2E_SEEDS="0 1 2"; SCALE_SEEDS="0 1 2"; EPIS=200; fi
SCENS="highway merge stopgo"
mkdir -p logs results

has() { [[ " $STAGES " == *" $1 "* ]]; }

if has check; then
  python tests/test_logic.py && python tests/test_shield.py && python scripts/smoke_test.py
fi

if has nl2ltl; then
  python nl2spec/corpus_stats.py --data "$DS"
  python nl2spec/retrieval_baseline.py --data "$DS"
  python nl2spec/gen_ma_corpus.py
  python nl2spec/train_bart.py --data "$DS" --out nl2spec/out/bart_canonical --with_tsd 2>&1 | tee logs/bart_canonical.log
  python nl2spec/train_bart.py --data "$DS" --out nl2spec/out/bart_free --no_constraint 2>&1 | tee logs/bart_free.log
  if [[ "${LLM:-0}" == "1" ]]; then   # optional, needs ~16 GB VRAM for a 7B model in bf16
    python nl2spec/llm_translate.py --data "$DS" --model "${LLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}" --shots 8 --out nl2spec/out/llm_8shot
  fi
  SYS="retrieval=nl2spec/out/retrieval bart-free=nl2spec/out/bart_free bart-constrained=nl2spec/out/bart_canonical"
  [[ -d nl2spec/out/llm_8shot ]] && SYS="$SYS llm-8shot=nl2spec/out/llm_8shot"
  python nl2spec/evaluate_translations.py --data "$DS" --systems $SYS
  python nl2spec/error_analysis.py --data "$DS" --systems $SYS
  python nl2spec/make_spec_sources.py --data "$DS"
  cp nl2spec/out/bart_canonical/tsd_specs.json nl2spec/out/spec_sources/bart.json || true
fi

if has rl; then
  : > logs/jobs.txt
  for sc in $SCENS; do for s in $SEEDS; do
    for m in ippo mappo mappo_rs mappo_as mappo_rs_as mappo_lag mappo_shield specmarl \
             specmarl_nodistill specmarl_noshield specmarl_indep specmarl_noshape specmarl_noas specmarl_nolag specmarl_ippo; do
      [[ -f runs/${sc}_${m}_s${s}/model.pt ]] || echo "$JOBENV python scripts/train.py --scenario $sc --method $m --seed $s --iterations $ITERS > logs/${sc}_${m}_s${s}.log 2>&1" >> logs/jobs.txt
    done
  done; done
  # end-to-end: controller uses translated / corrupted specifications
  for sc in $SCENS; do for s in $E2E_SEEDS; do
    for f in nl2spec/out/spec_sources/{bart,retrieval,mut_k1_r0,mut_k1_r1,mut_k1_r2,mut_k2_r0,mut_k2_r1,mut_k2_r2}.json; do
      [[ -f $f ]] || continue
      t=$(basename "$f" .json)
      [[ -f runs/${sc}_specmarl_${t}_s${s}/model.pt ]] || echo "$JOBENV python scripts/train.py --scenario $sc --method specmarl --seed $s --iterations $ITERS --overrides $f --tag $t > logs/${sc}_specmarl_${t}_s${s}.log 2>&1" >> logs/jobs.txt
    done
  done; done
  # scalability / penetration rate (reviewer round 2, A1)
  for s in $SCALE_SEEDS; do
    for m in mappo_lag mappo_shield specmarl_indep specmarl; do
      for spec in "highway 2" "highway 8" "merge 6" "merge 8" "stopgo 2" "stopgo 8"; do
        set -- $spec; sc=$1; n=$2
        [[ -f runs/${sc}_${m}_N${n}_s${s}/model.pt ]] || echo "$JOBENV python scripts/train.py --scenario $sc --method $m --seed $s --iterations $ITERS --n_agents $n --tag N$n > logs/${sc}_${m}_N${n}_s${s}.log 2>&1" >> logs/jobs.txt
      done
    done
  done
  # sensitivity: distillation weight and cost budget (A6), merge only
  for s in $SCALE_SEEDS; do
    for opt in "--distill 0.0 --tag d0.0" "--distill 0.1 --tag d0.1" "--distill 1.0 --tag d1.0" "--lag_budget 0.0 --tag b0.0" "--lag_budget 0.1 --tag b0.1"; do
      t=${opt##* }
      [[ -f runs/merge_specmarl_${t}_s${s}/model.pt ]] || echo "$JOBENV python scripts/train.py --scenario merge --method specmarl --seed $s --iterations $ITERS $opt > logs/merge_specmarl_${t}_s${s}.log 2>&1" >> logs/jobs.txt
    done
  done
  echo "$(wc -l < logs/jobs.txt) training jobs, $JOBS in parallel"
  xargs -P "$JOBS" -I{} bash -c "{}" < logs/jobs.txt || echo "WARNING: some training jobs failed - run scripts/clean_incomplete.py and restart"
fi

if has comfort; then   # comfort study: main learned methods retrained with hard-brake + jerk penalty (tag cf)
  : > logs/jobs_cf.txt
  for sc in $SCENS; do for s in $SEEDS; do
    for m in ippo mappo mappo_rs mappo_as mappo_rs_as mappo_lag mappo_shield specmarl; do
      [[ -f runs/${sc}_${m}_cf_s${s}/model.pt ]] || echo "$JOBENV python scripts/train.py --scenario $sc --method $m --seed $s --iterations $ITERS --comfort --tag cf > logs/${sc}_${m}_cf_s${s}.log 2>&1" >> logs/jobs_cf.txt
    done
  done; done
  echo "$(wc -l < logs/jobs_cf.txt) comfort training jobs, $JOBS in parallel"
  xargs -P "$JOBS" -I{} bash -c "{}" < logs/jobs_cf.txt || echo "WARNING: some comfort jobs failed - run scripts/clean_incomplete.py and restart"
fi

if has eval; then
  python scripts/evaluate_all.py --runs runs --episodes $EPIS --skip_existing 2>&1 | tee logs/eval.log
  if [[ "${LLM:-0}" == "1" ]]; then
    for sc in $SCENS; do
      python -m specmarl.baselines.llm_driver --scenario $sc --model "${LLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}" --episodes 20 --out results/eval/${sc}_llm_driver_s0_nominal.json
    done
  fi
fi

if has robust; then
  python scripts/robustness_eval.py --runs runs --methods specmarl mappo_shield --seeds 0 1 2 --episodes 100 2>&1 | tee logs/robust.log || true
fi

if has sumo; then
  if ! command -v sumo >/dev/null; then   # SUMO ships as a pip wheel (eclipse-sumo)
    pip install eclipse-sumo traci sumolib >/dev/null 2>&1 || true
  fi
  if [[ -z "${SUMO_HOME:-}" ]]; then export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)" 2>/dev/null || echo ""); fi
  if command -v sumo >/dev/null; then
    mkdir -p results/sumo
    python sumo/closed_loop.py --native --sumo_dir "$DATA/simulation/highwayenv" --episodes 30 --out results/sumo/native.json
    for m in mappo mappo_lag mappo_shield specmarl; do for s in 0 1 2; do
      [[ -f runs/highway_${m}_s${s}/model.pt ]] && python sumo/closed_loop.py --run runs/highway_${m}_s${s} \
          --sumo_dir "$DATA/simulation/highwayenv" --episodes 30 --out results/sumo/highway_${m}_s${s}.json
    done; done
    python scripts/sumo_table.py
  else
    echo "SUMO not found - skipping closed-loop SUMO evaluation (set SUMO_HOME and PATH)"
  fi
fi

if has tables; then
  python scripts/make_tables.py
  python scripts/make_extra_tables.py
  python scripts/make_figures.py || true
  python scripts/make_paper_figures.py || true
  python scripts/make_manifold_figure.py paper/figures || true
  python scripts/make_latent_figure.py --runs runs --scenario merge --seed 0 || true
  python scripts/spec_table.py
  python scripts/pack_results.py
fi
echo DONE
