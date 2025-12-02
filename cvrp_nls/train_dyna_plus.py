import os
import math
import random
import time

from tqdm import tqdm
import scipy
import scipy.special
import scipy.stats as stats
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from net import NetDyna
from utils import gen_pyg_data, load_val_dataset, gen_instance
from world_model import WorldModel
from policy_sampler import PolicySampler

import wandb


EPS = 1e-10
T = 5


def calculate_log_pb_uniform(paths: torch.Tensor):
    """Calculate uniform backward probability (TB loss)"""
    _pi1 = paths.detach().cpu().numpy()
    n_nodes = np.count_nonzero(_pi1, axis=1)
    _pi2 = _pi1[:, 1:] - _pi1[:, :-1]
    n_routes = np.count_nonzero(_pi2, axis=1) - n_nodes
    _pi3 = _pi1[:, 2:] - _pi1[:, :-2]
    n_multinode_routes = np.count_nonzero(_pi3, axis=1) - n_nodes
    log_b_p = - scipy.special.gammaln(n_routes + 1) - n_multinode_routes * math.log(2)
    return torch.from_numpy(log_b_p).to(paths.device).float()


def calculate_log_pb_uniform_detailed(paths: torch.Tensor):
    """Calculate detailed backward probabilities for DB loss (per step)"""
    _pi1 = paths.detach().cpu().numpy()
    batch_size, max_tour_length = _pi1.shape
    
    log_b_p_matrix = np.zeros((batch_size, max_tour_length-1))
    log_b_f_matrix = np.zeros((batch_size, max_tour_length-1))

    for t in range(2, max_tour_length + 1):
        _sub_pi = _pi1[:, :t]
        n_nodes = np.count_nonzero(_sub_pi, axis=1)

        _pi2 = _sub_pi[:, 1:] - _sub_pi[:, :-1]
        n_routes = np.count_nonzero(_pi2, axis=1) - (n_nodes - 1)

        _pi3 = _sub_pi[:, 2:] - _sub_pi[:, :-2]
        n_multinode_routes = np.count_nonzero(_pi3, axis=1) - n_nodes

        if t-1 < max_tour_length-1:
            log_b_f = - scipy.special.gammaln(n_routes + 1) - n_multinode_routes * math.log(2)
            log_b_f_matrix[:, t - 1] = log_b_f
        
        log_b_p = -np.log(n_routes + n_multinode_routes + 1e-10)
        current_nodes = _sub_pi[:, -1]
        mask = (current_nodes == 0)
        log_b_p_filtered = np.where(mask, log_b_p, 0)
        log_b_p_matrix[:, t-2] = log_b_p_filtered

    return torch.from_numpy(log_b_f_matrix).to(paths.device).float(), \
           torch.from_numpy(log_b_p_matrix).to(paths.device).float()


def forward_calculate(paths_raw, heu_mat, device):
    """Calculate forward probabilities per edge for DB loss"""
    path_lengths = torch.tensor([len(p) for p in paths_raw], device=device)
    max_path_len = path_lengths.max().item() - 1

    padded_paths = torch.full((len(paths_raw), max_path_len + 1), -1, device=device)
    for i, path in enumerate(paths_raw):
        if isinstance(path, torch.Tensor):
            padded_paths[i, : len(path)] = path.clone()
        else:
            padded_paths[i, : len(path)] = torch.tensor(path, device=device)

    start_nodes = padded_paths[:, :-1]
    end_nodes = padded_paths[:, 1:]

    valid_mask = (start_nodes != -1) & (end_nodes != -1)
    heu_mat = heu_mat.clone().fill_diagonal_(1)
    
    path_edge_probs = torch.zeros_like(start_nodes, dtype=torch.float32, device=device)
    path_edge_probs[valid_mask] = heu_mat[start_nodes[valid_mask], end_nodes[valid_mask]]
    path_edge_probs[valid_mask] = torch.log(path_edge_probs[valid_mask] + EPS)
    
    path_edge_probs1 = torch.cumsum(path_edge_probs, dim=1)
    return path_edge_probs, path_edge_probs1 - path_edge_probs


def Z_calculate(paths, x, device):
    """Calculate Z values for DB loss"""
    u = paths.permute(1, 0)  # (n_ants, max_seq_len)
    Z = x[u[:, :-1]]
    Z_b = x[u[:, 1:]]
    Z = torch.cumsum(Z, dim=1)
    col_indices = torch.arange(1, Z.shape[1] + 1, device=Z.device, dtype=torch.float32)
    Z = Z / col_indices
    col_indices = torch.arange(2, Z.shape[1] + 2, device=Z.device, dtype=torch.float32)
    Z_b = Z_b / col_indices
    return Z.squeeze(-1), Z_b.squeeze(-1)


def gen_costs_cumulative(distances, paths):
    """Generate cumulative costs for DB loss"""
    u = paths.permute(1, 0)  # (n_ants, max_seq_len)
    v = torch.roll(u, shifts=-1, dims=1)
    reward = distances[u[:, :-1], v[:, :-1]]
    reward = torch.cumsum(reward, dim=1)
    return reward


def train_instance(
        model,
        optimizer,
        world_model,
        wm_optimizer,
        data,
        n_ants,
        device,
        cost_w=1.0,
        invtemp=1.0,
        guided_exploration=False,
        shared_energy_norm=False,
        beta=100.0,
        it=0,
        planning_steps=5,
        use_wandb=False,
        use_hybrid_loss=True,
    ):
    model.train()
    world_model.train()

    ##################################################
    # wandb
    _train_mean_cost = 0.0
    _train_min_cost = 0.0
    _train_entropy = 0.0
    _logZ_mean = torch.tensor(0.0, device=device)
    ##################################################
    sum_loss = torch.tensor(0.0, device=device)
    sum_wm_loss = torch.tensor(0.0, device=device)
    count = 0

    for pyg_data, demands, distances, positions in data:
        # Forward pass of Policy
        heu_vec, logZ, x_emb = model(pyg_data, return_logZ=True)
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS
        
        # Extract logZ and node embeddings for DB loss
        if isinstance(logZ, tuple):
            logZ = logZ[0]
        if isinstance(logZ, torch.Tensor) and logZ.numel() > 1:
            logZ = logZ[0]
        if isinstance(logZ, torch.Tensor) and logZ.ndim > 0:
            logZ = logZ.reshape([])
        
        # Extract node embeddings (for Z calculation in DB loss)
        x = x_emb[:, 0] if x_emb.ndim > 1 else x_emb

        # 1. Real Experience
        sampler = PolicySampler(
            distances=distances.to(device),
            demand=demands.to(device),
            n_ants=n_ants,
            heuristic=heu_mat.to(device),
            device=device,
        )

        costs, log_probs, paths = sampler.sample(invtemp=invtemp)
        advantage = (costs - (costs.mean() if shared_energy_norm else 0.0))
        
        # World Model Update
        pred_rewards = world_model(pyg_data, paths.T)
        wm_loss = F.mse_loss(pred_rewards, costs.detach().float())
        sum_wm_loss += wm_loss

        # Policy Update (Real) - Hybrid Loss (TB + DB)
        # TB Loss
        forward_flow_tb = log_probs.sum(0) + logZ.expand(n_ants)
        backward_flow_tb = calculate_log_pb_uniform(paths.T) - advantage.detach() * beta
        tb_loss = torch.pow(forward_flow_tb - backward_flow_tb, 2).mean()
        sum_loss += tb_loss
        
        # DB Loss (if enabled)
        if use_hybrid_loss:
            log_b_f_matrix, back_pro = calculate_log_pb_uniform_detailed(paths.T)
            forward, forward_pro = forward_calculate(paths.T, heu_mat, device)
            Z, Z_b = Z_calculate(paths, x, device)
            reward = gen_costs_cumulative(distances, paths)
            reward = reward - reward.mean(0)
            reward_f = torch.roll(reward, shifts=1, dims=1)
            reward_f[:, 0] = 0
            reward_f = reward_f - reward_f.mean(0)
            
            weighted_advantage = reward
            weighted_advantage_f = reward_f
            
            forward_flow_db = forward + Z - (weighted_advantage_f.detach()) * beta
            backward_flow_db = back_pro - (weighted_advantage.detach()) * beta + Z_b
            db_loss = torch.pow(forward_flow_db - backward_flow_db, 2).mean()
            sum_loss += db_loss

        # 2. Planning (Imaginary Experience)
        for _ in range(planning_steps):
            _, log_probs_imag, paths_imag = sampler.sample(invtemp=invtemp)
            pred_costs_imag = world_model(pyg_data, paths_imag.T).detach()
            advantage_imag = (pred_costs_imag - (pred_costs_imag.mean() if shared_energy_norm else 0.0))
            
            # TB Loss for planning
            forward_flow_imag = log_probs_imag.sum(0) + logZ.expand(n_ants)
            backward_flow_imag = calculate_log_pb_uniform(paths_imag.T) - advantage_imag * beta
            tb_loss_imag = torch.pow(forward_flow_imag - backward_flow_imag, 2).mean()
            sum_loss += tb_loss_imag
            
            # DB Loss for planning (if enabled)
            if use_hybrid_loss:
                log_b_f_matrix_imag, back_pro_imag = calculate_log_pb_uniform_detailed(paths_imag.T)
                forward_imag, forward_pro_imag = forward_calculate(paths_imag.T, heu_mat, device)
                Z_imag, Z_b_imag = Z_calculate(paths_imag, x, device)
                
                reward_imag = gen_costs_cumulative(distances, paths_imag)
                reward_imag = reward_imag - reward_imag.mean(0)
                reward_f_imag = torch.roll(reward_imag, shifts=1, dims=1)
                reward_f_imag[:, 0] = 0
                reward_f_imag = reward_f_imag - reward_f_imag.mean(0)
                
                forward_flow_db_imag = forward_imag + Z_imag - (reward_f_imag.detach()) * beta
                backward_flow_db_imag = back_pro_imag - (reward_imag.detach()) * beta + Z_b_imag
                db_loss_imag = torch.pow(forward_flow_db_imag - backward_flow_db_imag, 2).mean()
                sum_loss += db_loss_imag

        count += 1

        ##################################################
        # wandb
        if use_wandb:
            _train_mean_cost += costs.mean().item()
            _train_min_cost += costs.min().item()

            normed_heumat = heu_mat / heu_mat.sum(dim=1, keepdim=True)
            entropy = -(normed_heumat * torch.log(normed_heumat)).sum(dim=1).mean()
            _train_entropy += entropy.item()
            _logZ_mean += logZ
        ##################################################

    # Normalize loss by total steps
    total_steps = count * (1 + planning_steps) * (2 if use_hybrid_loss else 1)
    sum_loss = sum_loss / total_steps
    sum_wm_loss = sum_wm_loss / count
    
    loss = sum_loss

    optimizer.zero_grad()
    wm_optimizer.zero_grad()
    
    loss.backward()
    sum_wm_loss.backward()
    
    torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=3.0, norm_type=2)
    torch.nn.utils.clip_grad_norm_(parameters=world_model.parameters(), max_norm=3.0, norm_type=2)
    
    optimizer.step()
    wm_optimizer.step()

    ##################################################
    # wandb
    if use_wandb:
        wandb.log(
            {
                "train_mean_cost": _train_mean_cost / count,
                "train_min_cost": _train_min_cost / count,
                "train_entropy": _train_entropy / count,
                "train_loss": sum_loss.item(),
                "wm_loss": sum_wm_loss.item(),
                "cost_w": cost_w,
                "invtemp": invtemp,
                "logZ": _logZ_mean.item() / count,
                "beta": beta,
            },
            step=it,
        )
    ##################################################


def generate_traindata(count, n_node, k_sparse, device, tam=False):
    for _ in range(count):
        instance = demands, distance, _ = gen_instance(n_node, device, tam)
        yield gen_pyg_data(demands, distance, device, k_sparse), *instance


def train_epoch(
    n_node,
    k_sparse,
    n_ants,
    epoch,
    steps_per_epoch,
    net,
    optimizer,
    world_model,
    wm_optimizer,
    device,
    tam=False,
    batch_size=1,
    cost_w=0.98,
    invtemp=1.0,
    guided_exploration=False,
    shared_energy_norm=False,
    beta=100.0,
    planning_steps=5,
    use_wandb=False,
    use_hybrid_loss=True,
):
    for i in tqdm(range(steps_per_epoch), desc="Train", dynamic_ncols=True):
        it = (epoch - 1) * steps_per_epoch + i
        data = generate_traindata(batch_size, n_node, k_sparse, device, tam)
        train_instance(
            net, optimizer, world_model, wm_optimizer, data, n_ants, device,
            cost_w, invtemp, guided_exploration, shared_energy_norm, beta, it,
            planning_steps, use_wandb, use_hybrid_loss
        )


@torch.no_grad()
def infer_instance(model, pyg_data, demands, distances, positions, n_ants, device):
    model.eval()
    heu_vec, _, _ = model(pyg_data, return_logZ=True)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS

    sampler = PolicySampler(
        distances=distances.to(device),
        demand=demands.to(device),
        n_ants=n_ants,
        heuristic=heu_mat.to(device),
        device=device,
    )

    costs, _, _ = sampler.sample()
    baseline = costs.mean().item()
    best_sample_cost = costs.min().item()
    
    return np.array([baseline, best_sample_cost])


@torch.no_grad()
def validation(val_list, n_ants, net, device, epoch, steps_per_epoch, use_wandb=False):
    stats = []
    for data, demands, distances, positions in tqdm(val_list, desc="Val", dynamic_ncols=True):
        stats.append(infer_instance(net, data, demands, distances, positions, n_ants, device))
    avg_stats = [i.item() for i in np.stack(stats).mean(0)]

    ##################################################
    print(f"epoch {epoch}: baseline={avg_stats[0]:.4f}, best={avg_stats[1]:.4f}")
    # Wandb
    if use_wandb:
        wandb.log(
            {
                "val_baseline": avg_stats[0],
                "val_best_sample_cost": avg_stats[1],
                "epoch": epoch,
            },
            step=epoch * steps_per_epoch,
        )
    ##################################################

    return avg_stats[1]


def train(
        n_nodes,
        k_sparse,
        n_ants,
        n_val_ants,
        steps_per_epoch,
        epochs,
        device,
        lr=1e-4,
        lr_wm=1e-3,
        batch_size=3,
        val_size=None,
        val_interval=5,
        pretrained=None,
        savepath="../pretrained/cvrp_dyna_plus",
        run_name="",
        cost_w_schedule_params=(0.5, 1.0, 5),
        invtemp_schedule_params=(0.8, 1.0, 5),
        guided_exploration=False,
        shared_energy_norm=False,
        beta_schedule_params=(50, 500, 5),
        planning_steps=5,
        tam=False,
        use_wandb=False,
        use_hybrid_loss=True,
    ):
    savepath = os.path.join(savepath, str(n_nodes), run_name)
    os.makedirs(savepath, exist_ok=True)

    net = NetDyna(gfn=True, Z_out_dim=1).to(device)
    if pretrained:
        net.load_state_dict(torch.load(pretrained, map_location=device))
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr * 0.1)

    # World Model
    world_model = WorldModel(embedding_dim=32, hidden_dim=128).to(device)
    wm_optimizer = torch.optim.AdamW(world_model.parameters(), lr=lr_wm)

    val_list = load_val_dataset(n_nodes, k_sparse, device, tam)
    val_list = val_list[:(val_size or len(val_list))]

    best_result = validation(val_list, n_val_ants, net, device, 0, steps_per_epoch, use_wandb)

    sum_time = 0
    for epoch in range(1, epochs + 1):
        # Schedules
        cost_w_min, cost_w_max, cost_w_flat_epochs = cost_w_schedule_params
        cost_w = cost_w_min + (cost_w_max - cost_w_min) * min((epoch - 1) / (epochs - cost_w_flat_epochs), 1.0)

        invtemp_min, invtemp_max, invtemp_flat_epochs = invtemp_schedule_params
        invtemp = invtemp_min + (invtemp_max - invtemp_min) * min((epoch - 1) / (epochs - invtemp_flat_epochs), 1.0)

        beta_min, beta_max, beta_flat_epochs = beta_schedule_params
        if epochs - beta_flat_epochs > 1:
            beta = beta_min + (beta_max - beta_min) * min(math.log(epoch) / math.log(epochs - beta_flat_epochs), 1.0)
        else:
            beta = beta_max

        start = time.time()
        train_epoch(
            n_nodes, k_sparse, n_ants, epoch, steps_per_epoch, net, optimizer,
            world_model, wm_optimizer, device, tam, batch_size, cost_w, invtemp,
            guided_exploration, shared_energy_norm, beta, planning_steps, use_wandb, use_hybrid_loss
        )
        sum_time += time.time() - start

        if epoch % val_interval == 0:
            curr_result = validation(val_list, n_val_ants, net, device, epoch, steps_per_epoch, use_wandb)
            if curr_result < best_result:
                torch.save(net.state_dict(), os.path.join(savepath, f'best.pt'))
                best_result = curr_result

            torch.save(net.state_dict(), os.path.join(savepath, f"{epoch}.pt"))

        scheduler.step()

    print('\ntotal training duration:', sum_time)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("nodes", metavar='N', type=int, help="Problem scale")
    parser.add_argument("-k", "--k_sparse", type=int, default=None, help="k_sparse")
    parser.add_argument("-l", "--lr", metavar='η', type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--lr_wm", type=float, default=1e-3, help="Learning rate for World Model")
    parser.add_argument("-d", "--device", type=str,
                        default=("cuda:0" if torch.cuda.is_available() else "cpu"),
                        help="The device to train NNs")
    parser.add_argument("-p", "--pretrained", type=str, default=None, help="Path to pretrained model")
    parser.add_argument("-a", "--ants", type=int, default=20, help="Number of ants (in sampling)")
    parser.add_argument("-va", "--val_ants", type=int, default=50, help="Number of ants for validation")
    parser.add_argument("-b", "--batch_size", type=int, default=5, help="Batch size")
    parser.add_argument("-s", "--steps", type=int, default=20, help="Steps per epoch")
    parser.add_argument("-e", "--epochs", type=int, default=50, help="Epochs to run")
    parser.add_argument("-v", "--val_size", type=int, default=10, help="Number of instances for validation")
    parser.add_argument("-o", "--output", type=str, default="../pretrained/cvrp_dyna_plus",
                        help="The directory to store checkpoints")
    parser.add_argument("--val_interval", type=int, default=5, help="The interval to validate model")
    parser.add_argument("--planning_steps", type=int, default=5, help="Number of planning steps per real step")
    ### Logging
    parser.add_argument("--disable_wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--run_name", type=str, default="", help="Run name")
    ### invtemp
    parser.add_argument("--invtemp_min", type=float, default=1.0, help='Inverse temperature min')
    parser.add_argument("--invtemp_max", type=float, default=1.0, help='Inverse temperature max')
    parser.add_argument("--invtemp_flat_epochs", type=int, default=5, help='Inverse temperature flat epochs')
    ### Energy Norm
    parser.add_argument("--disable_shared_energy_norm", action='store_true', help='Disable shared energy normalization')
    parser.add_argument("--beta_min", type=float, default=50, help='Beta min')
    parser.add_argument("--beta_max", type=float, default=500, help='Beta max')
    parser.add_argument("--beta_flat_epochs", type=int, default=5, help='Beta flat epochs')
    ### Energy Reshaping
    parser.add_argument("--cost_w_min", type=float, default=0.5, help='Cost weight min')
    parser.add_argument("--cost_w_max", type=float, default=0.99, help='Cost weight max')
    parser.add_argument("--cost_w_flat_epochs", type=int, default=5, help='Cost weight flat epochs')
    ### Hybrid Loss
    parser.add_argument("--disable_hybrid_loss", action="store_true", help="Disable hybrid loss (use TB only)")
    ### Dataset
    parser.add_argument("--tam", action="store_true", help="Use TAM dataset")
    ### Seed
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    args = parser.parse_args()

    if args.k_sparse is None:
        args.k_sparse = args.nodes // 5

    device = args.device if torch.cuda.is_available() else "cpu"
    use_wandb = not args.disable_wandb

    # seed everything
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    ##################################################
    # wandb
    run_name = f"[{args.run_name}]" if args.run_name else ""
    run_name += f"cvrp{args.nodes}{'-tam' if args.tam else ''}_sd{args.seed}_dyna_plus"
    if use_wandb:
        wandb.init(project=f"gfacs-cvrp_dyna_plus", name=run_name)
        wandb.config.update(args)
    ##################################################

    train(
        args.nodes,
        args.k_sparse,
        args.ants,
        args.val_ants,
        args.steps,
        args.epochs,
        device,
        lr=args.lr,
        lr_wm=args.lr_wm,
        batch_size=args.batch_size,
        val_size=args.val_size,
        val_interval=args.val_interval,
        pretrained=args.pretrained,
        savepath=args.output,
        run_name=run_name,
        cost_w_schedule_params=(args.cost_w_min, args.cost_w_max, args.cost_w_flat_epochs),
        invtemp_schedule_params=(args.invtemp_min, args.invtemp_max, args.invtemp_flat_epochs),
        guided_exploration=False,  # Dyna doesn't use guided exploration
        shared_energy_norm=(not args.disable_shared_energy_norm),
        beta_schedule_params=(args.beta_min, args.beta_max, args.beta_flat_epochs),
        planning_steps=args.planning_steps,
        tam=args.tam,
        use_wandb=use_wandb,
        use_hybrid_loss=(not args.disable_hybrid_loss),
    )
