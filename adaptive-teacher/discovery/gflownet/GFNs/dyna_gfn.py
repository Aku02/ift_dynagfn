"""
Dyna-style GFlowNet with World Models

Integrates world model predictions into trajectory balance training.
Uses planning steps with imaginary trajectories to improve sample efficiency.
"""

import torch
import torch.nn.functional as F
import wandb
import numpy as np
from typing import List
from .basegfn import BaseTBGFlowNet, tensor_to_np
from ..world_models_modular import create_world_model, ModelB_PartialStateReward
from ..data import Experience


class DynaGFN(BaseTBGFlowNet):
    """
    Dyna-style GFlowNet that uses world models for planning.
    
    Training procedure:
    1. Real Experience: Sample trajectories, compute TB loss with real rewards
    2. Planning (Imaginary Experience): Sample trajectories, use world model to predict rewards, compute TB loss
    """
    
    def __init__(self, args, mdp, actor):
        super().__init__(args, mdp, actor)
        print('Model: DynaGFN')
        
        # Create world model
        self.world_model = create_world_model(
            model_type=args.world_model_type,
            args=args,
            actor=actor,
            device=args.device
        )
        
        # Separate optimizer for world model
        self.wm_optimizer = torch.optim.AdamW(
            self.world_model.parameters(),
            lr=args.lr_policy  # Use same learning rate as policy
        )
        
        # Planning steps
        self.planning_steps = args.planning_steps
        
        # Beta for advantage computation (use REWARD_EXP from MDP, or args.beta)
        # In discovery tasks, beta is typically the reward exponent, not the advantage scaling
        # We use a separate parameter for advantage scaling
        self.advantage_beta = getattr(args, 'advantage_beta', 100.0)
        
        # HER (Hindsight Experience Replay) - only for QM9
        self.use_her = getattr(args, 'use_her', False) and args.setting == 'qm9str'
        self.her_ratio = getattr(args, 'her_ratio', 0.5)
        self.her_last_n_steps = getattr(args, 'her_last_n_steps', None)  # None means use all steps
        
        # Energy normalization
        self.shared_energy_norm = getattr(args, 'shared_energy_norm', False)
        
        # Add world model to nets for device management
        self.nets.append(self.world_model)
    
    def generate_her_trajectories(self, batch: List[Experience]) -> List[Experience]:
        """
        Generate HER-like trajectories using Model B to label partial trajectories.
        Only works with Model B and for QM9.
        
        For each trajectory in batch, we create partial trajectories by:
        1. Taking a trajectory with terminal reward R
        2. For each partial trajectory (last N steps), use Model B to predict V(τ_t) ≈ R
        3. Create new Experience objects with these predicted rewards
        
        Args:
            batch: List of Experience objects with full trajectories
        
        Returns:
            List of Experience objects with partial trajectories and predicted rewards
        """
        if not self.use_her or not isinstance(self.world_model, ModelB_PartialStateReward):
            return []
        
        if not batch:
            return []
        
        her_batch = []
        
        for exp in batch:
            traj = exp.traj
            terminal_reward = exp.r
            traj_len = len(traj)
            
            # Determine start index based on her_last_n_steps
            # If her_last_n_steps is None, use all steps (start from 1 to skip root)
            # Otherwise, only consider the last her_last_n_steps states
            if self.her_last_n_steps is None:
                # Use all steps (skip root at index 0)
                start_idx = 1
            else:
                # Only consider the last her_last_n_steps states
                start_idx = max(1, traj_len - self.her_last_n_steps)
            
            # Create partial trajectories for each position from start_idx to traj_len-1
            for end_idx in range(start_idx, traj_len):
                # Create partial trajectory up to end_idx (inclusive)
                partial_traj = traj[:end_idx + 1]
                partial_x = partial_traj[-1]  # Final state of partial trajectory
                
                # Create a temporary Experience for Model B prediction
                temp_exp = Experience(
                    traj=partial_traj,
                    x=partial_x,
                    r=terminal_reward,  # Will be replaced with prediction
                    logr=torch.log(torch.tensor(terminal_reward, dtype=torch.float32, device=self.args.device))
                )
                her_batch.append(temp_exp)
        
        if not her_batch:
            return []
        
        # Use Model B to predict rewards for all partial trajectories at once
        with torch.no_grad():
            self.world_model.eval()
            # Model B forward with return_all=False gives prediction for final state
            pred_rewards = self.world_model.forward(her_batch, return_all=False)  # (N_her,)
            pred_rewards = torch.clamp(pred_rewards, min=1e-8)  # Ensure positive
            self.world_model.train()
        
        # Create final HER Experience objects with predicted rewards
        her_experiences = []
        for i, temp_exp in enumerate(her_batch):
            pred_r = pred_rewards[i].item()
            pred_logr = torch.log(pred_rewards[i])
            
            her_exp = Experience(
                traj=temp_exp.traj,
                x=temp_exp.x,
                r=pred_r,
                logr=pred_logr,
                logp_guide=temp_exp.logp_guide  # Preserve if exists
            )
            her_experiences.append(her_exp)
        
        # Sample subset based on her_ratio
        if len(her_experiences) > 0:
            n_her = len(her_experiences)
            n_her_selected = int(n_her * self.her_ratio)
            if n_her_selected > 0 and n_her_selected < n_her:
                indices = np.random.choice(n_her, size=n_her_selected, replace=False)
                her_experiences = [her_experiences[idx] for idx in indices]
            elif n_her_selected == 0:
                her_experiences = []
        
        return her_experiences
    
    def train(self, batch, log=True):
        """Train on real experience and planning (imaginary experience)"""
        return self.train_dyna(batch, log=log)
    
    def train_dyna(self, batch, log=True):
        """
        Dyna training step:
        1. Real Experience: Update policy and world model on real trajectories
        2. Planning: Update policy on imaginary trajectories using world model predictions
        """
        # 1. Real Experience
        # Compute TB loss on real trajectories
        fwd_chain = self.batch_traj_fwd_logp(batch)
        back_chain = self.batch_traj_back_logp(batch)
        
        # Get real rewards (convert to tensor if needed - exp.r is typically a float)
        real_rewards = torch.FloatTensor([exp.r for exp in batch]).to(self.args.device)
        real_log_rewards = torch.stack([exp.logr for exp in batch]).to(self.args.device)
        
        # Generate HER trajectories if enabled (only for QM9)
        her_batch = []
        if self.use_her:
            her_batch = self.generate_her_trajectories(batch)
        
        # Combine original and HER batches
        combined_batch = batch.copy()
        if len(her_batch) > 0:
            combined_batch.extend(her_batch)
        
        # Get combined rewards for normalization
        if len(her_batch) > 0:
            her_rewards = torch.FloatTensor([exp.r for exp in her_batch]).to(self.args.device)
            combined_rewards = torch.cat([real_rewards, her_rewards], dim=0)
        else:
            combined_rewards = real_rewards
        
        # Apply energy normalization if enabled
        if self.shared_energy_norm:
            reward_mean = combined_rewards.mean()
            # Normalize rewards by subtracting mean, then clamp to ensure positivity
            normalized_rewards = combined_rewards - reward_mean
            normalized_rewards = torch.clamp(normalized_rewards, min=1e-8)
            # Re-center advantage after clamping
            advantage = normalized_rewards - normalized_rewards.mean()
            # Update rewards in combined_batch (for HER trajectories)
            if len(her_batch) > 0:
                # Split normalized rewards back
                n_original = len(batch)
                normalized_real = normalized_rewards[:n_original]
                normalized_her = normalized_rewards[n_original:]
                # Update real_rewards for original batch
                real_rewards = normalized_real
                # Update HER batch rewards (create new Experience objects)
                updated_her_batch = []
                for i, exp in enumerate(her_batch):
                    new_r = normalized_her[i].item()
                    new_logr = torch.log(normalized_her[i])
                    updated_exp = Experience(
                        traj=exp.traj,
                        x=exp.x,
                        r=new_r,
                        logr=new_logr,
                        logp_guide=exp.logp_guide
                    )
                    updated_her_batch.append(updated_exp)
                # Update combined_batch
                combined_batch = batch + updated_her_batch
        else:
            # No normalization - use original advantage
            advantage = real_rewards - real_rewards.mean()
        
        # Compute forward and backward chains for combined batch if HER is enabled
        if len(her_batch) > 0:
            combined_fwd_chain = self.batch_traj_fwd_logp(combined_batch)
            combined_back_chain = self.batch_traj_back_logp(combined_batch)
            
            # Target: mix back_chain with logp_guide if available
            targets = []
            for i, exp in enumerate(combined_batch):
                if hasattr(exp, 'logp_guide') and exp.logp_guide is not None:
                    w = self.args.target_mix_backpolicy_weight
                    exp_logr = exp.logr if isinstance(exp.logr, torch.Tensor) else torch.tensor(exp.logr, device=self.args.device)
                    target = w * combined_back_chain[i] + (1 - w) * (exp.logp_guide + exp_logr)
                else:
                    # Use advantage-based target
                    target = combined_back_chain[i] - advantage[i].detach() * self.advantage_beta
                targets.append(target)
            targets = torch.stack(targets)
            
            # TB loss on combined experience (original + HER)
            tb_losses = torch.square(combined_fwd_chain - targets)
        else:
            # Target: mix back_chain with logp_guide if available
            targets = []
            for i, exp in enumerate(batch):
                if hasattr(exp, 'logp_guide') and exp.logp_guide is not None:
                    w = self.args.target_mix_backpolicy_weight
                    target = w * back_chain[i] + (1 - w) * (exp.logp_guide + real_log_rewards[i])
                else:
                    # Use advantage-based target
                    target = back_chain[i] - advantage[i].detach() * self.advantage_beta
                targets.append(target)
            targets = torch.stack(targets)
            
            # TB loss on real experience only
            tb_losses = torch.square(fwd_chain - targets)
        
        tb_losses = torch.clamp(tb_losses, max=5000)
        fwd_chain_for_error = combined_fwd_chain if len(her_batch) > 0 else fwd_chain
        tb_error = torch.where(fwd_chain_for_error < targets, 20*tb_losses, tb_losses)
        adv_reward = torch.log(tb_error + 1.001)
        real_tb_loss = torch.mean(tb_losses)
        
        # World Model Update (on real experience)
        wm_loss = self.world_model.compute_loss(batch, real_rewards)
        
        # 2. Planning (Imaginary Experience)
        planning_losses = []
        for _ in range(self.planning_steps):
            # Sample imaginary trajectories from current policy
            with torch.no_grad():
                # Sample new trajectories using current policy
                # Note: batch_fwd_sample will compute real rewards, but we use world model predictions instead
                imaginary_batch = self.batch_fwd_sample(len(batch), epsilon=self.args.explore_epsilon)
            
            # Predict rewards using World Model (instead of using real rewards from batch_fwd_sample)
            pred_rewards = self.world_model.predict_for_planning(imaginary_batch)
            pred_log_rewards = torch.log(pred_rewards + 1e-8)
            
            # Compute TB loss on imaginary trajectories
            fwd_chain_imag = self.batch_traj_fwd_logp(imaginary_batch)
            back_chain_imag = self.batch_traj_back_logp(imaginary_batch)
            
            # Apply energy normalization to planning rewards if enabled
            if self.shared_energy_norm:
                pred_reward_mean = pred_rewards.mean()
                normalized_pred_rewards = pred_rewards - pred_reward_mean
                normalized_pred_rewards = torch.clamp(normalized_pred_rewards, min=1e-8)
                advantage_imag = normalized_pred_rewards - normalized_pred_rewards.mean()
            else:
                # Compute advantage from predicted rewards
                advantage_imag = pred_rewards - pred_rewards.mean()
            
            # Target for imaginary trajectories
            targets_imag = back_chain_imag - advantage_imag.detach() * self.advantage_beta
            
            # TB loss on imaginary experience
            tb_losses_imag = torch.square(fwd_chain_imag - targets_imag)
            tb_losses_imag = torch.clamp(tb_losses_imag, max=5000)
            planning_losses.append(torch.mean(tb_losses_imag))
        
        # Combine losses
        total_planning_loss = sum(planning_losses) / len(planning_losses) if planning_losses else torch.tensor(0.0, device=self.args.device)
        total_loss = real_tb_loss + total_planning_loss
        
        # Backward pass
        for opt in self.optimizers:
            opt.zero_grad()
        self.wm_optimizer.zero_grad()
        
        total_loss.backward()
        wm_loss.backward()
        
        # Clip gradients
        for param_set in self.clip_grad_norm_params:
            torch.nn.utils.clip_grad_norm_(param_set, self.args.clip_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.args.clip_grad_norm)
        
        # Update
        for opt in self.optimizers:
            opt.step()
        self.wm_optimizer.step()
        self.clamp_logZ()
        
        if log:
            real_tb_loss_np = tensor_to_np(real_tb_loss)
            wm_loss_np = tensor_to_np(wm_loss)
            planning_loss_np = tensor_to_np(total_planning_loss) if planning_losses else 0.0
            adv_reward_np = tensor_to_np(adv_reward).mean()
            
            log_msg = f'Dyna training - Real TB: {real_tb_loss_np:.4f}, WM: {wm_loss_np:.4f}, Planning: {planning_loss_np:.4f}'
            if self.use_her:
                log_msg += f', HER: {len(her_batch)} trajectories'
            if self.shared_energy_norm:
                log_msg += ', Energy Norm: ON'
            print(log_msg)
            
            log_dict = {
                'Dyna Real TB loss': real_tb_loss_np,
                'World Model loss': wm_loss_np,
                'Planning loss': planning_loss_np,
                'Dyna TB reward': adv_reward_np,
                'Advantage Beta': self.advantage_beta,
            }
            if self.use_her:
                log_dict['HER trajectories'] = len(her_batch)
            if self.shared_energy_norm:
                log_dict['Energy Normalization'] = 1
            wandb.log(log_dict)
        
        return adv_reward
    
    def save_params(self, file):
        """Save model parameters including world model"""
        print('Saving checkpoint model ...')
        from pathlib import Path
        Path('/'.join(file.split('/')[:-1])).mkdir(parents=True, exist_ok=True)
        torch.save({
            'policy_fwd': self.policy_fwd.state_dict(),
            'policy_back': self.policy_back.state_dict(),
            'logZ': self.logZ,
            'world_model': self.world_model.state_dict(),
        }, file)
        return
    
    def load_for_eval_from_checkpoint(self, file):
        """Load model parameters including world model"""
        print(f'Loading checkpoint model ...')
        checkpoint = torch.load(file)
        self.policy_fwd.load_state_dict(checkpoint['policy_fwd'])
        self.policy_back.load_state_dict(checkpoint['policy_back'])
        self.logZ = checkpoint['logZ']
        if 'world_model' in checkpoint:
            self.world_model.load_state_dict(checkpoint['world_model'])
        for net in self.nets:
            net.eval()
        return

