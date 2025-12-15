"""
  qm9 as string
  Dyna-style learning with world models
"""
import os
import pickle, functools
import numpy as np
from tqdm import tqdm
import torch

import gflownet.trainers as trainers
from gflownet.MDPs import molstrmdp
from gflownet.monitor import TargetRewardDistribution, Monitor, diversity
from gflownet.GFNs import models

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import GetMorganFingerprintAsBitVect
from rdkit.DataStructs import FingerprintSimilarity


class QM9stringMDP(molstrmdp.MolStrMDP):
  def __init__(self, args):
    super().__init__(args)
    self.args = args

    x_to_r_file = args.x_to_r_file

    # Read from file
    print(f'Loading data ...')
    with open(x_to_r_file, 'rb') as f:
      self.oracle = pickle.load(f)
    
    # scale rewards
    py = np.array(list(self.oracle.values()))

    self.SCALE_REWARD_MIN = args.scale_reward_min
    self.SCALE_REWARD_MAX = args.scale_reward_max
    self.REWARD_EXP = args.beta
    self.REWARD_MAX = max(py)

    py = np.maximum(py, self.SCALE_REWARD_MIN)
    py = py ** self.REWARD_EXP
    self.scale = self.SCALE_REWARD_MAX / max(py)
    py = py * self.scale + 1e-12

    self.scaled_oracle = {x: y for x, y in zip(self.oracle.keys(), py) if y > 0}
    assert min(self.scaled_oracle.values()) > 0
    
    # Create content-based lookup as fallback (in case state objects don't match exactly)
    # This helps when state objects are recreated and don't match by identity
    self.scaled_oracle_by_content = {}
    self.oracle_by_content = {}
    for state_obj, reward in self.scaled_oracle.items():
      # Handle both state objects and content strings as keys
      content_key = state_obj.content if hasattr(state_obj, 'content') else str(state_obj)
      self.scaled_oracle_by_content[content_key] = reward
    for state_obj, reward in self.oracle.items():
      content_key = state_obj.content if hasattr(state_obj, 'content') else str(state_obj)
      self.oracle_by_content[content_key] = reward
    
    # compute true expected reward and logz (needed for evaluation)
    py_original = np.array(list(self.oracle.values()))
    py_original = np.maximum(py_original, self.SCALE_REWARD_MIN)
    log_py = np.log(py_original)
    
    self.logZ = torch.logsumexp(torch.from_numpy(log_py * self.REWARD_EXP), 0).item()
    logr_square = torch.logsumexp(torch.from_numpy(log_py * (self.REWARD_EXP + 1)), 0).item()
    self.expected_reward = np.exp(logr_square - self.logZ)
    
    log_py_scaled = log_py * self.REWARD_EXP
    log_scale = np.log(self.SCALE_REWARD_MAX) - max(log_py_scaled)
    log_py_scaled = log_py_scaled + log_scale
    self.logZ_scaled = torch.logsumexp(torch.from_numpy(log_py_scaled).float(), dim=0).item()
    logr_square_scaled = torch.logsumexp(torch.from_numpy(log_py_scaled + log_py).float(), dim=0).item()
    self.expected_reward_scaled = np.exp(logr_square_scaled - self.logZ_scaled)
    
    print(f"Beta: {self.REWARD_EXP}\tExpected reward: {self.expected_reward:.2f}\tLogZ: {self.logZ:.2f}")
    
    # generate samples from true distribution (needed for evaluation)
    all_samples = list(self.oracle.keys())
    # Extract content from state objects if needed
    all_sample_contents = [s.content if hasattr(s, 'content') else s for s in all_samples]
    true_dist = np.exp(log_py * self.REWARD_EXP - self.logZ)
    true_samples_idx = np.random.choice(len(self.oracle), size=args.eval_num_samples, p=true_dist)
    self.true_samples = [self.state(all_sample_contents[i], is_leaf=True) for i in true_samples_idx]

    true_dist_scaled = np.exp(log_py_scaled - self.logZ_scaled)
    true_samples_idx_scaled = np.random.choice(len(self.oracle), size=args.eval_num_samples, p=true_dist_scaled)
    self.true_samples_scaled = [self.state(all_sample_contents[i], is_leaf=True) for i in true_samples_idx_scaled]

    # define modes as top % of xhashes and diversity metrics
    if args.mode_metric == "threshold":
      if os.path.exists(f"datasets/qm9str/modes_percentile_{args.mode_percentile}.pkl"):
        with open(f"datasets/qm9str/modes_percentile_{args.mode_percentile}.pkl", "rb") as f:
          self.modes = pickle.load(f)
      else:
        mode_percentile = args.mode_percentile
        self.mode_r_threshold = np.percentile(py, 100*(1-mode_percentile))
        num_modes = int(len(self.scaled_oracle) * mode_percentile)
        sorted_xs = sorted(self.scaled_oracle, key=self.scaled_oracle.get)
        self.modes = set([x.content for x in sorted_xs[-num_modes:]])
        with open(f"datasets/qm9str/modes_percentile_{args.mode_percentile}.pkl", "wb") as f:
          pickle.dump(self.modes, f)
    elif args.mode_metric == "tanimoto":
      if os.path.exists(f"datasets/qm9str/modes_tanimoto_div{args.mode_div_threshold}_percentile_{args.mode_percentile}.pkl"):
        with open(f"datasets/qm9str/modes_tanimoto_div{args.mode_div_threshold}_percentile_{args.mode_percentile}.pkl", "rb") as f:
          self.modes = pickle.load(f)
      else:
        mode_percentile = args.mode_percentile
        self.mode_r_threshold = np.percentile(py, 100*(1-mode_percentile))
        self.mode_div_threshold = args.mode_div_threshold
        
        print(f"Computing modes with tanimoto diversity threshold {self.mode_div_threshold}...")
        self.modes = set()
        for x, y in tqdm(self.scaled_oracle.items()):
          y = self.scaled_oracle[x]
          if y >= self.mode_r_threshold:
            if len(self.modes) == 0:
              self.modes.add(x)
            else:
              flag = False
              for mode in self.modes:
                div = self.dist_states(x, mode)
                if div <= self.mode_div_threshold:
                  flag = True
                  break
              if not flag:
                self.modes.add(x)
        self.modes = set([x.content for x in self.modes])
        with open(f"datasets/qm9str/modes_tanimoto_div{args.mode_div_threshold}_percentile_{args.mode_percentile}.pkl", "wb") as f:
          pickle.dump(self.modes, f)
    
    print(f"Mode metric: {args.mode_metric}\tFound num modes: {len(self.modes)}")

  # Core
  def reward(self, x):
    assert x.is_leaf, 'Error: Tried to compute reward on non-leaf node.'
    # Try direct lookup first (if oracle keys are state objects that match by __eq__)
    if x in self.scaled_oracle:
      return self.scaled_oracle[x]
    # Fallback to content-based lookup (in case state objects don't match by identity)
    elif x.content in self.scaled_oracle_by_content:
      return self.scaled_oracle_by_content[x.content]
    else:
      # Novel molecule not in training set - return minimum scaled reward
      # This can happen when policy explores beyond training distribution
      min_reward = min(self.scaled_oracle.values()) if self.scaled_oracle else 1e-12
      return min_reward
  
  def real_reward(self, x):
    assert x.is_leaf, 'Error: Tried to compute reward on non-leaf node.'
    # Try direct lookup first
    if x in self.oracle:
      return np.maximum(self.oracle[x], self.SCALE_REWARD_MIN)
    # Fallback to content-based lookup
    elif x.content in self.oracle_by_content:
      return np.maximum(self.oracle_by_content[x.content], self.SCALE_REWARD_MIN)
    else:
      # Novel molecule - return minimum reward
      return self.SCALE_REWARD_MIN

  def is_mode(self, x, r):
    if self.args.mode_metric == "threshold":
      return r >= self.mode_r_threshold
    else:
      return x.content in self.modes
  
  def unnormalize(self, r):
    r = r / self.scale
    r = r ** (1 / self.REWARD_EXP)
    return r

  # Diversity
  def dist_states(self, state1, state2):
    """ Tanimoto similarity on morgan fingerprints """
    fp1 = self.get_morgan_fp(state1)
    fp2 = self.get_morgan_fp(state2)
    return 1 - FingerprintSimilarity(fp1, fp2)

  @functools.lru_cache(maxsize=None)
  def get_morgan_fp(self, state):
    mol = self.state_to_mol(state)
    fp = GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    return fp

  """
    Interpretation & visualization
  """
  def make_monitor(self):
    """ Make monitor, called during training. """
    target = TargetRewardDistribution()
    rs_all = list(self.scaled_oracle.values())
    target.init_from_base_rewards(rs_all)
    return Monitor(self.args, target, dist_func=self.dist_states,
                   is_mode_f=self.is_mode,
                   unnormalize=self.unnormalize)


def main(args):
  print('Running experiment qm9str with Dyna-style learning...')
 
  # Dyna model
  mdp = QM9stringMDP(args)
  actor = molstrmdp.MolStrActor(args, mdp)
  model = models.make_model(args, mdp, actor)
  monitor = mdp.make_monitor()
  trainer = trainers.Trainer(args, model, mdp)
  
  trainer.learn()
  return

