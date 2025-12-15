# DynaGFN: Model-Based Planning for Generative Flow Networks

This repository contains the implementation of "DynaGFN: Model-Based Planning for Generative Flow Networks".

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management. To install:

1. Install uv (if not already installed):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Install dependencies:
```bash
uv sync
```

This will install all dependencies specified in `pyproject.toml` and `uv.lock`.

## Usage

### 1. Experiments with the Deceptive Hypergrid

Navigate to the `adaptive-teacher/grid/` directory:

```bash
cd adaptive-teacher/grid/
```

Run experiments with different world models (A, B, C) using the following commands:

```bash
python trainer_dyna_better.py --seed 42 --agent tb_dyna --world_model A --ndim 2 --horizon 256 --run_name "dyna_wmA_tb" --logger wandb --plot &
python trainer_dyna_better.py --seed 42 --agent tb_dyna --world_model B --ndim 2 --horizon 256 --run_name "dyna_wmB_tb" --logger wandb --plot &
python trainer_dyna_better.py --seed 42 --agent tb_dyna --world_model C --ndim 2 --horizon 256 --run_name "dyna_wmC_tb" --logger wandb --plot &
```

Additional examples with advanced features:

```bash
python trainer_dyna_better.py --seed 42 --agent tb_dyna --world_model A --use_gafn --ri_scale 0.3 --run_name "dyna_wmA_gafn_riscale0.3" --ndim 2 --horizon 256 --logger wandb --plot &
python trainer_dyna_better.py --seed 42 --agent tb_dyna --world_model A --use_teacher --run_name "dyna_wmA_teacher" --ndim 2 --horizon 256 --logger wandb --plot &
python trainer_dyna_better.py --seed 42 --agent tb_dyna --world_model A --use_buffer --buffer_pri reward --run_name "dyna_wmA_PRT" --ndim 2 --horizon 256 --logger wandb --plot &
python trainer_dyna_better.py --seed 42 --agent tb_dyna --world_model A --use_teacher --use_buffer --buffer_pri reward --run_name "dyna_wmA_teacher_PRT" --ndim 2 --horizon 256 --logger wandb --plot &
```

For more details on running experiments, see [`adaptive-teacher/grid/README.md`](adaptive-teacher/grid/README.md).

### 2. Combinatorial Optimization Problems

#### CVRP (Capacitated Vehicle Routing Problem)

Navigate to the `cvrp_nls/` directory:

```bash
cd cvrp_nls/
```

Train DynaGFN for CVRP:

```bash
python train_dyna_modular.py $N
```

For more details on running and other options, see [`cvrp_nls/README.md`](cvrp_nls/README.md).

#### TSP (Traveling Salesman Problem)

Navigate to the `tsp_nls/` directory:

```bash
cd tsp_nls/
```

Train DynaGFN for TSP:

```bash
python train_dyna.py $N
```

For more details on running and other options, see [`tsp_nls/README.md`](tsp_nls/README.md).

### 3. Discovery Tasks

Navigate to the `adaptive-teacher/discovery/` directory:

```bash
cd adaptive-teacher/discovery/
```

Run experiments:

```bash
python runexpwb.py --setting qm9str --model teacher

# With PRT
python runexpwb.py --setting qm9str --model teacher --offline_select prt

# With PER
python runexpwb.py --setting qm9str --model teacher --per True
```

For additional setup instructions and more details, see [`adaptive-teacher/discovery/README.md`](adaptive-teacher/discovery/README.md).

## Acknowledgements

We thank the authors of [GFACS](https://github.com/ai4co/gfacs) (Ant Colony Sampling with GFlowNets for Combinatorial Optimization) and [Adaptive Teacher](https://github.com/alstn12088/adaptive-teacher) for their valuable codebases, which this work builds upon. This repository contains code adapted from both projects.
