<div align="center">

# SpecMARL

### Shielded Multi-Agent Reinforcement Learning from Natural-Language Traffic Rules for Cooperative Automated Driving

[![Paper](https://img.shields.io/badge/Paper-IEEE%20T--IV%20(under%20review)-00629B?style=for-the-badge&logo=ieee&logoColor=white)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![tests](https://img.shields.io/github/actions/workflow/status/Inam-DataScientist/SpecMARL/tests.yml?branch=main&label=tests&style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/Inam-DataScientist/SpecMARL/actions/workflows/tests.yml)

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![SUMO](https://img.shields.io/badge/SUMO-1.18%2B-2E8B57)](https://eclipse.dev/sumo/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-BART-FFD21E)](https://huggingface.co/docs/transformers)
[![Release](https://img.shields.io/github/v/release/Inam-DataScientist/SpecMARL?label=checkpoints%20%26%20raw%20results&color=blueviolet)](https://github.com/Inam-DataScientist/SpecMARL/releases)
[![Stars](https://img.shields.io/github/stars/Inam-DataScientist/SpecMARL?style=social)](https://github.com/Inam-DataScientist/SpecMARL)

**Natural-language traffic rules &rarr; temporal logic &rarr; automata &rarr; a provably correct coordinated shield + constrained MAPPO.**

[Overview](#overview) &bull; [Results](#key-results) &bull; [Installation](#installation) &bull; [Quick start](#quick-start) &bull; [Reproduce the paper](#reproducing-the-paper) &bull; [Repository layout](#repository-layout) &bull; [Citation](#citation)

</div>

---

## Overview

Automated vehicles must obey traffic rules that are written in natural language, and many rules couple the decisions of several vehicles (*"two vehicles must not change into the same gap"*, *"the lag vehicle must yield to a merging vehicle within 1 s"*). **SpecMARL** turns such rules into enforceable constraints for multi-agent reinforcement learning:

<p align="center"><img src="docs/overview.png" width="100%" alt="SpecMARL overview"></p>

| Step | What happens |
|:---:|---|
| **1&ndash;2** | Rules from a task specification document are translated (BART with grammar-constrained decoding) into a **bounded-response safety fragment of LTL** and checked for **exact semantic equivalence** with a reference. |
| **3** | Each rule is compiled into a **DFA** by formula progression; a **safety game** on the DFA decides whether the rule is *shieldable* or *soft*. |
| **4** | Soft rules enter **centralized-critic MAPPO** as per-requirement **Lagrangian constraints**; a **shield-distillation** loss makes the policy compliant on its own. |
| **5** | At run time, AVs decide in priority order, broadcast one intention (V2V), and a **coordinated shield** admits only actions that keep every automaton in its winning region &mdash; provably, also under **message loss** (robust fallback) and, with margin-inflated atoms, under bounded **perception noise**. |

## Key results

Held-out evaluation, 4 AVs among heterogeneous IDM/MOBIL human drivers, **5 seeds &times; 200 episodes** (full tables with 95% CIs in [`paper/tables`](paper/tables)).

| Method | Highway viol. / at-fault (%) | Merge viol. / at-fault (%) | Stop&go viol. / at-fault (%) |
|---|:---:|:---:|:---:|
| IDM/MOBIL | 69.3 / 0.4 | 95.3 / 1.7 | 83.4 / 1.4 |
| MAPPO | 100.0 / 4.0 | 100.0 / 11.1 | 100.0 / 14.7 |
| MAPPO-Lagrangian | 0.2 / 0.0 | 70.1 / 7.0 | 9.2 / 1.9 |
| MAPPO + shield | 0.0 / 0.5 | 36.2 / 0.5 | 0.0 / 1.4 |
| **SpecMARL (ours)** | **0.0 / 0.0** | **3.8 / 0.4** | **0.0 / 0.0** |

- **Policy compliant without the shield:** 0.5 / 5.7 / 0.7 % violations, vs. 100 % for shielded policies trained without distillation.
- **Robust:** zero violations of shieldable rules under any V2V message-loss rate; compliant under unseen dense/aggressive traffic and with 2&ndash;8 AVs (shield &le; 3.8 ms per step).
- **Transfers to SUMO** (Krauss/LC2013 traffic, unseen in training): 0 collisions, 0 violations.
- **NL&rarr;LTL:** paraphrase accuracy is uninformative (a retrieval baseline scores 100 % on paraphrases and 0 % on unseen formulas); constrained BART reaches 90.5 % exact equivalence on unseen compositions.

<p align="center"><img src="docs/fig_tradeoff.png" width="95%" alt="Safety vs. efficiency"></p>

<details>
<summary><b>More figures</b> (scenarios, latent space, robustness)</summary>

<p align="center"><img src="docs/fig_scenarios.png" width="95%" alt="Scenarios"></p>
<p align="center"><img src="docs/fig_latent.png" width="95%" alt="Policy latent space"></p>
<p align="center"><img src="docs/fig_robust.png" width="95%" alt="Robustness"></p>

</details>

## Installation

```bash
git clone https://github.com/Inam-DataScientist/SpecMARL.git
cd SpecMARL
python -m venv venv && source venv/bin/activate      # Python 3.8 or newer
pip install -r requirements.txt                      # pick the torch build matching your CUDA
pytest -q tests                                       # logic + shield unit tests
```

Optional, for the SUMO closed loop:

```bash
pip install eclipse-sumo traci sumolib
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")
# headless servers may need: apt install -y libxrender1 libxext6 libsm6
```

## Quick start

```bash
# smoke test: builds every environment, compiles all automata, runs a short training
python scripts/smoke_test.py

# train SpecMARL on the merge scenario (CPU is fine: the networks are small, the simulator is the bottleneck)
python scripts/train.py --scenario merge --method specmarl --seed 0 --device cpu

# evaluate every trained run on 200 held-out episodes
python scripts/evaluate_all.py --runs runs --episodes 200
```

**Scenarios:** `highway`, `merge`, `stopgo`.
**Methods (trainable):** `ippo`, `mappo`, `mappo_rs`, `mappo_as`, `mappo_rs_as`, `mappo_lag`, `mappo_shield`, `specmarl`, and ablations `specmarl_{nodistill,noshield,indep,noshape,noas,nolag,ippo}`. IDM/MOBIL baselines are evaluated by `evaluate_all.py` without training.
**Useful flags:** `--n_agents` (scalability), `--comfort` (hard-brake/jerk penalty), `--distill`, `--lag_budget` (sensitivity), `--overrides spec.json` (train with translated specifications).

## Reproducing the paper

All tables and figures are produced by one pipeline:

```bash
DATA=/path/to/Data DEVICE=cpu JOBS=32 bash run_all.sh              # full run
QUICK=1 DATA=/path/to/Data bash run_all.sh                           # reduced budget
STAGES="eval robust tables" DATA=/path/to/Data bash run_all.sh       # selected stages
```

| Stage | Output |
|---|---|
| `check` | unit tests and automaton/shieldability report |
| `nl2ltl` | retrieval and BART translators, semantic-equivalence evaluation, error analysis, translated specs |
| `rl` | 15 methods &times; 3 scenarios &times; 5 seeds, end-to-end, scalability and sensitivity runs |
| `comfort` | main methods retrained with the comfort penalty |
| `eval` / `robust` | held-out, unseen-traffic, noise, message-loss and priority evaluations |
| `sumo` | closed-loop SUMO transfer |
| `tables` | `paper/tables/*.tex`, `paper/figures/*.pdf` |

`DATA` must contain `nl2ltl/datasets/<scenario>/{train,val,test}_seed.jsonl` plus `canonical.json`, and `simulation/highwayenv/highway.sumocfg` for SUMO.
The paper's runs used `DEVICE=cpu` on a 2&times;A800 server. If training jobs are killed (e.g., by GPU-sharing limits), run `python scripts/clean_incomplete.py` and restart &mdash; finished runs are skipped.

### Pretrained checkpoints and raw results

Download from [**Releases**](https://github.com/Inam-DataScientist/SpecMARL/releases):

| Asset | Content | Unzip into |
|---|---|---|
| `checkpoints.zip` | `runs/*/model.pt`, configs, training logs | repo root |
| `results_pack.zip` | per-episode evaluation JSONs, robustness and SUMO results, training logs | repo root |
| `bart_translator.zip` *(optional)* | fine-tuned BART NL&rarr;LTL model | repo root |

With the checkpoints in place, `STAGES="eval robust sumo tables" bash run_all.sh` regenerates every number without retraining; with `results_pack.zip` alone, `STAGES=tables` regenerates the tables.

## Repository layout

```
specmarl/
  logic/        ltl.py (parser, progression, DFA, equivalence, safety games), spec_library.py (TSD, R1-R6, C1-C2)
  envs/         highway_ma.py (multi-agent simulator, IDM/MOBIL humans), spec_env.py (labelling, monitors, noise)
  shield/       shield.py (coordinated shield, robust/optimistic fallback)
  rl/           mappo.py (MAPPO, Lagrangian, distillation), methods.py (all baselines and ablations)
  eval/         evaluate.py, stats.py (hierarchical bootstrap, Welch tests)
nl2spec/        NL->LTL corpus, retrieval baseline, BART training, grammar-constrained decoding, evaluation
sumo/           closed_loop.py (TraCI bridge)
scripts/        train / evaluate / robustness / tables / figures / packing
tests/          unit tests
paper/          generated tables and figures used in the manuscript
results/        NL->LTL scores and SUMO results (full raw results in the release)
run_all.sh      end-to-end pipeline
```

## Traffic rules (task specification document)

| ID | Rule | Shieldable |
|---|---|:---:|
| R1 | No lane change toward an occupied side zone (blind spot or RSS-unsafe gap) | &check; |
| R2 | No acceleration above the speed limit | &check; |
| R3 | No acceleration when the time gap is below the minimum | &check; |
| R4 | Brake within 1 s when time-to-collision is critical | &check; |
| R5 | Do not remain on the on-ramp near its end | soft |
| R6 | Brake hard when closer than the RSS safe distance | &check; |
| C1 | Two nearby AVs must not change into the same lane simultaneously | &check; |
| C2 | The lag AV must yield to a merging AV within 1 s | &check; |

## Citation

If you use this code, please cite:

```bibtex
@article{wang2026specmarl,
  title   = {Shielded Multi-Agent Reinforcement Learning from Natural-Language Traffic Rules for Cooperative Automated Driving},
  author  = {Wang, KeMing and Bai, ShiBo},
  journal = {IEEE Transactions on Intelligent Vehicles},
  note    = {Under review},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE). Contact: KeMing Wang (kmwang@swjtu.edu.cn), Southwest Jiaotong University.
