'''
  Run experiment with wandb logging for Dyna-style GFlowNet.

  Usage:
  python rundynawb.py --setting tfbind8

  Note: wandb isn't compatible with running scripts in subdirs:
    e.g., python -m exps.chess.chessgfn
  So we call wandb init here.
'''
import random
import torch
import wandb
import options
import numpy as np
from attrdict import AttrDict

from exps.tfbind8 import tfbind8_oracle_dyna
from exps.qm9str import qm9str_dyna
from exps.sehstr import sehstr_dyna
# from exps.rna import rna_dyna

setting_calls = {
  'tfbind8': lambda args: tfbind8_oracle_dyna.main(args),
  'qm9str': lambda args: qm9str_dyna.main(args),
  'sehstr': lambda args: sehstr_dyna.main(args),
  # 'rna': lambda args: rna_dyna.main(args),
}


def main(args):
  print(f'Using {args.setting} with Dyna-style learning...')
  exp_f = setting_calls[args.setting]
  exp_f(args)
  return

def set_seed(seed=0):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed(seed)


if __name__ == '__main__':
  args = options.parse_args()
  
  # Check for disable_wandb flag
  import sys
  disable_wandb = '--disable_wandb' in sys.argv
  
  set_seed(args.seed)
  
  # Build run_name first (before wandb init so we can use it)
  run_name = args.model
  if args.model == 'subtb':
    run_name += f"{args.lamda}"
  
  if args.offline_select == "prt":
    run_name += "_" + args.offline_select
  if args.per:
    run_name += "_" + "per"
    
  run_name += "_" + f"epsilon{args.explore_epsilon}"
  
  if args.sa_or_ssr == "ssr":
    run_name += "_" + args.sa_or_ssr

  if args.ls:
    run_name += "_" + "ls"
    if args.deterministic:
      run_name += "_" + "deterministic"
    run_name += "_" + f"k{args.k}"
    run_name += "_" + f"i{args.i}"
    
  run_name += "_" + f"beta{args.beta}"
  run_name += "_" + f"seed{args.seed}"
  run_name += "_" + f"buffer_size{args.replay_buffer_size}"
  run_name += "_" + f"alpha{args.alpha}"
  
  # Dyna-specific parameters (use getattr with defaults for backward compatibility)
  planning_steps = getattr(args, 'planning_steps', 1)
  world_model_type = getattr(args, 'world_model_type', 'B')
  run_name += "_" + f"dyna_planning{planning_steps}"
  run_name += "_" + f"wm{world_model_type}"
  
  # HER and Energy Normalization (only for QM9)
  if args.setting == 'qm9str':
    use_her = getattr(args, 'use_her', False)
    shared_energy_norm = getattr(args, 'shared_energy_norm', False)
    if use_her:
      her_ratio = getattr(args, 'her_ratio', 0.5)
      her_last_n_steps = getattr(args, 'her_last_n_steps', None)
      if her_last_n_steps is None:
        run_name += "_" + f"her{her_ratio}_all"
      else:
        run_name += "_" + f"her{her_ratio}_n{her_last_n_steps}"
    if shared_energy_norm:
      run_name += "_" + "enorm"
  
  run_name = run_name.upper()
  
  if not disable_wandb:
    if args.setting == "rna":
      args.saved_models_dir = f"{args.saved_models_dir}/L{args.rna_length}_RNA{args.rna_task}/" 
      wandb.init(project=f"{args.wandb_project}-L{args.rna_length}-{args.rna_task}-dyna",
                 config=args,
                 mode=args.wandb_mode,
                 name=run_name)
    else:
      wandb.init(project=f"{args.wandb_project}-dyna",
                 config=args, 
                 mode=args.wandb_mode,
                 name=run_name)
    args = AttrDict(wandb.config)
  else:
    # If wandb is disabled, use args directly
    print("Wandb disabled for debugging")
    args = AttrDict(vars(args))
  
  args.run_name = run_name
  print(f"Save model into {args.run_name}")

  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  args.device = device
 
  main(args)

