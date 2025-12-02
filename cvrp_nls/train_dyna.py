import os
import math
import random
import time

from tqdm import tqdm
import scipy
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
    # paths.shape: (batch, max_tour_length)
    # paths are start with 0 and end with 0

    _pi1 = paths.detach().cpu().numpy()
    # shape: (batch, max_tour_length)

    n_nodes = np.count_nonzero(_pi1, axis=1)
    _pi2 = _pi1[:, 1:] - _pi1[:, :-1]
    n_routes = np.count_nonzero(_pi2, axis=1) - n_nodes
    _pi3 = _pi1[:, 2:] - _pi1[:, :-2]
    n_multinode_routes = np.count_nonzero(_pi3, axis=1) - n_nodes
    log_b_p = - scipy.special.gammaln(n_routes + 1) - n_multinode_routes * math.log(2)

    return torch.from_numpy(log_b_p).to(paths.device).float()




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
        
        # In Dyna (No ACO), we disable guided exploration that relies on NLS.
        # We assume Z_out_dim=1.
        if isinstance(logZ, tuple):
             logZ = logZ[0]
        if isinstance(logZ, torch.Tensor) and logZ.numel() > 1:
             logZ = logZ[0]
        if isinstance(logZ, torch.Tensor) and logZ.ndim > 0:
             logZ = logZ.reshape([])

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
        # paths shape: (SeqLen, Batch). WorldModel expects (Batch, SeqLen).
        pred_rewards = world_model(pyg_data, paths.T)
        wm_loss = F.mse_loss(pred_rewards, costs.detach().float())
        sum_wm_loss += wm_loss

        # Policy Update (Real)
        forward_flow = log_probs.sum(0) + logZ.expand(n_ants)
        backward_flow = calculate_log_pb_uniform(paths.T) - advantage.detach() * beta
        tb_loss = torch.pow(forward_flow - backward_flow, 2).mean()
        sum_loss += tb_loss

        # 2. Planning (Imaginary Experience)
        for _ in range(planning_steps):
            # Sample imaginary trajectories from current policy
            # We can reuse the sampler since heuristic is the same (unless we update it inside the loop, which we don't)
            # Actually, we should resample to get new paths.
            _, log_probs_imag, paths_imag = sampler.sample(invtemp=invtemp)
            
            # Predict rewards using World Model
            pred_costs_imag = world_model(pyg_data, paths_imag.T).detach()
            
            advantage_imag = (pred_costs_imag - (pred_costs_imag.mean() if shared_energy_norm else 0.0))
            
            forward_flow_imag = log_probs_imag.sum(0) + logZ.expand(n_ants)
            backward_flow_imag = calculate_log_pb_uniform(paths_imag.T) - advantage_imag * beta
            tb_loss_imag = torch.pow(forward_flow_imag - backward_flow_imag, 2).mean()
            sum_loss += tb_loss_imag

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

    sum_loss = sum_loss / (count * (1 + planning_steps)) # Normalize by total steps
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
):
    for i in tqdm(range(steps_per_epoch), desc="Train", dynamic_ncols=True):
        it = (epoch - 1) * steps_per_epoch + i
        data = generate_traindata(batch_size, n_node, k_sparse, device, tam)
        train_instance(net, optimizer, world_model, wm_optimizer, data, n_ants, device, cost_w, invtemp, guided_exploration, shared_energy_norm, beta, it, planning_steps, use_wandb)


@torch.no_grad()
def validation(val_list, n_ants, net, epoch, steps_per_epoch, device, use_wandb=False):
    # Simplified validation using PolicySampler
    stats = []
    net.eval()
    for pyg_data, demands, distances, positions in tqdm(val_list, desc="Val", dynamic_ncols=True):
        heu_vec, _ = net(pyg_data) # NetDyna returns heu, x_emb. We just need heu.
        heu_mat = net.reshape(pyg_data, heu_vec) + EPS
        
        sampler = PolicySampler(
            distances=distances,
            demand=demands,
            n_ants=n_ants,
            heuristic=heu_mat,
            device=device,
        )
        costs, _, _ = sampler.sample()
        stats.append([costs.mean().item(), costs.min().item()])
        
    avg_stats = [i.item() for i in np.stack(stats).mean(0)]

    ##################################################
    print(f"epoch {epoch}:", avg_stats)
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

    return avg_stats[1] # Return best cost


def train(
        n_nodes,
        k_sparse,
        n_ants,
        n_val_ants,
        steps_per_epoch,
        epochs,
        device,
        tam=False,
        lr=1e-4,
        batch_size=3,
        val_size=None,
        val_interval=5,
        pretrained=None,
        savepath="../pretrained/cvrp_nls",
        run_name="",
        cost_w_schedule_params=(0.5, 1.0, 5),
        invtemp_schedule_params=(0.8, 1.0, 5),
        guided_exploration=False,
        shared_energy_norm=False,
        beta_schedule_params=(50, 500, 5),
        planning_steps=5,
        use_wandb=False,
    ):
    savepath = os.path.join(savepath, str(n_nodes), run_name)
    os.makedirs(savepath, exist_ok=True)

    net = NetDyna(gfn=True, Z_out_dim=1).to(device)
    world_model = WorldModel().to(device)
    
    if pretrained:
        net.load_state_dict(torch.load(pretrained, map_location=device))
        
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    wm_optimizer = torch.optim.AdamW(world_model.parameters(), lr=lr)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr * 0.1)
    wm_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(wm_optimizer, epochs, eta_min=lr * 0.1)

    val_list = load_val_dataset(n_nodes, k_sparse, device, tam)
    val_list = val_list[:(val_size or len(val_list))]

    best_result = validation(val_list, n_val_ants, net, 0, steps_per_epoch, device, use_wandb)

    sum_time = 0
    for epoch in range(1, epochs + 1):
        # Cost Weight Schedule
        cost_w_min, cost_w_max, cost_w_flat_epochs = cost_w_schedule_params
        cost_w = cost_w_min + (cost_w_max - cost_w_min) * min((epoch - 1) / (epochs - cost_w_flat_epochs), 1.0)

        # Heatmap Inverse Temperature Schedule
        invtemp_min, invtemp_max, invtemp_flat_epochs = invtemp_schedule_params
        invtemp = invtemp_min + (invtemp_max - invtemp_min) * min((epoch - 1) / (epochs - invtemp_flat_epochs), 1.0)

        # Beta Schedule
        beta_min, beta_max, beta_flat_epochs = beta_schedule_params
        if epochs - beta_flat_epochs <= 0:
            beta = beta_max
        else:
            beta = beta_min + (beta_max - beta_min) * min(math.log(epoch) / math.log(epochs - beta_flat_epochs), 1.0)

        start = time.time()
        train_epoch(
            n_nodes,
            k_sparse,
            n_ants,
            epoch,
            steps_per_epoch,
            net,
            optimizer,
            world_model,
            wm_optimizer,
            device,
            tam,
            batch_size,
            cost_w,
            invtemp,
            guided_exploration,
            shared_energy_norm,
            beta,
            planning_steps,
            use_wandb,
        )
        sum_time += time.time() - start

        if epoch % val_interval == 0:
            curr_result = validation(val_list, n_val_ants, net, epoch, steps_per_epoch, device, use_wandb)
            if curr_result < best_result:
                torch.save(net.state_dict(), os.path.join(savepath, f'best.pt'))
                best_result = curr_result

            torch.save(net.state_dict(), os.path.join(savepath, f"{epoch}.pt"))
            torch.save(world_model.state_dict(), os.path.join(savepath, f"wm_{epoch}.pt"))

        scheduler.step()
        wm_scheduler.step()

    print('\ntotal training duration:', sum_time)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("nodes", metavar='N', type=int, help="Problem scale")
    parser.add_argument("-k", "--k_sparse", type=int, default=None, help="k_sparse")
    parser.add_argument("-l", "--lr", metavar='η', type=float, default=5e-4, help="Learning rate")
    parser.add_argument("-d", "--device", type=str, 
                        default=("cuda:0" if torch.cuda.is_available() else "cpu"), 
                        help="The device to train NNs")
    parser.add_argument("-p", "--pretrained", type=str, default=None, help="Path to pretrained model")
    parser.add_argument("-a", "--ants", type=int, default=20, help="Number of ants (in ACO algorithm)")
    parser.add_argument("-va", "--val_ants", type=int, default=50, help="Number of ants for validation")
    parser.add_argument("-b", "--batch_size", type=int, default=5, help="Batch size")
    parser.add_argument("-s", "--steps", type=int, default=20, help="Steps per epoch")
    parser.add_argument("-e", "--epochs", type=int, default=50, help="Epochs to run")
    parser.add_argument("-v", "--val_size", type=int, default=10, help="Number of instances for validation")
    parser.add_argument("-o", "--output", type=str, default="../pretrained/cvrp_dyna_plus_planning_3",
                        help="The directory to store checkpoints")
    parser.add_argument("--val_interval", type=int, default=5, help="The interval to validate model")
    ### Logging
    parser.add_argument("--disable_wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--run_name", type=str, default="", help="Run name")
    ### invtemp
    parser.add_argument("--invtemp_min", type=float, default=1.0, help='Inverse temperature min for GFACS')
    parser.add_argument("--invtemp_max", type=float, default=1.0, help='Inverse temperature max for GFACS')
    parser.add_argument("--invtemp_flat_epochs", type=int, default=5, help='Inverse temperature flat epochs for GFACS')
    ### GFACS
    parser.add_argument("--disable_guided_exp", action='store_true', help='Disable guided exploration for GFACS')
    parser.add_argument("--disable_shared_energy_norm", action='store_true', help='Disable shared energy normalization for GFACS')
    parser.add_argument("--beta_min", type=float, default=None, help='Beta min for GFACS')
    parser.add_argument("--beta_max", type=float, default=None, help='Beta max for GFACS')
    parser.add_argument("--beta_flat_epochs", type=int, default=5, help='Beta flat epochs for GFACS')
    ### Energy Reshaping
    parser.add_argument("--cost_w_min", type=float, default=None, help='Cost weight min for GFACS')
    parser.add_argument("--cost_w_max", type=float, default=0.99, help='Cost weight max for GFACS')
    parser.add_argument("--cost_w_flat_epochs", type=int, default=5, help='Cost weight flat epochs for GFACS')
    ### Dataset
    parser.add_argument("--tam", action="store_true", help="Use TAM dataset")
    ### Seed
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    ### Dyna
    parser.add_argument("--planning_steps", type=int, default=3, help="Number of planning steps")

    args = parser.parse_args()

    if args.k_sparse is None:
        args.k_sparse = args.nodes // 5

    if args.beta_min is None:
        beta_min_map = {
            100: 200,
            200: 500,
            400: 500,
            500: 500,
            1000: 2000 if args.pretrained is not None else 500,
            2000: 2000 if args.pretrained is not None else 500,
        }
        args.beta_min = beta_min_map.get(args.nodes, 500) # Default to 500 if not found
    if args.beta_max is None:
        beta_max_map = {
            100: 1000,
            200: 2000,
            400: 2000,
            500: 2000,
            1000: 2000,
            2000: 3000,
        }
        args.beta_max = beta_max_map.get(args.nodes, 2000) # Default to 2000

    if args.cost_w_min is None:
        args.cost_w_min = 0.5 if args.pretrained is None else 0.8

    DEVICE = args.device if torch.cuda.is_available() else "cpu"
    USE_WANDB = not args.disable_wandb
    TAM = args.tam

    # seed everything
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    ##################################################
    # wandb
    run_name = f"[{args.run_name}]" if args.run_name else ""
    run_name += f"cvrp{args.nodes}{'-tam' if args.tam else ''}_sd{args.seed}_dyna"
    pretrained_name = (
        args.pretrained.replace("../pretrained/cvrp_nls/", "").replace("/", "_").replace(".pt", "")
        if args.pretrained is not None else None
    )
    run_name += f"{'' if pretrained_name is None else '_fromckpt-'+pretrained_name}"
    if USE_WANDB:
        wandb.init(project=f"gfacs-cvrp_dyna", name=run_name)
        wandb.config.update(args)
        wandb.config.update({"T": T, "model": "GFACS-Dyna", "tam": TAM})
    ##################################################

    train(
        args.nodes,
        args.k_sparse,
        args.ants,
        args.val_ants,
        args.steps,
        args.epochs,
        DEVICE,
        TAM,
        lr=args.lr,
        batch_size=args.batch_size,
        val_size=args.val_size,
        val_interval=args.val_interval,
        pretrained=args.pretrained,
        savepath=args.output,
        run_name=run_name,
        cost_w_schedule_params=(args.cost_w_min, args.cost_w_max, args.cost_w_flat_epochs),
        invtemp_schedule_params=(args.invtemp_min, args.invtemp_max, args.invtemp_flat_epochs),
        guided_exploration=(not args.disable_guided_exp),
        shared_energy_norm=(not args.disable_shared_energy_norm),
        beta_schedule_params=(args.beta_min, args.beta_max, args.beta_flat_epochs),
        planning_steps=args.planning_steps,
        use_wandb=USE_WANDB,
    )
