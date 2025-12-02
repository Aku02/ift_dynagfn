import math
import os
import random
import time

from tqdm import tqdm
import numpy as np
import scipy
import torch
import torch.nn.functional as F

from net import Net
from policy_sampler import PolicySampler
from utils import gen_instance, gen_pyg_data, load_val_dataset
from world_model import WorldModel

import wandb


EPS = 1e-10
T = 5


def calculate_log_pb_uniform(sols: torch.Tensor):
    # sols.shape: (batch, max_length)
    # sols are start with 0 and end with 0
    _sols = sols.detach().cpu().numpy()

    n_nodes = np.count_nonzero(_sols, axis=1)
    _pi2 = _sols[:, 1:] - _sols[:, :-1]
    n_routes = np.count_nonzero(_pi2, axis=1) - n_nodes
    log_p_b_outer = torch.tensor(-scipy.special.gammaln(n_routes + 1), device=sols.device)

    zero_indices = [np.where(sol == 0)[0] for sol in _sols]
    inner_list = [-scipy.special.gammaln(zero_idx[1:] - zero_idx[:-1]).sum() for zero_idx in zero_indices]
    log_p_b_inner = torch.tensor(inner_list, device=sols.device)

    return (log_p_b_outer + log_p_b_inner).float()


def train_instance(
    model,
    optimizer,
    world_model,
    wm_optimizer,
    batch_size,
    n_nodes,
    n_ants,
    device,
    invtemp=1.0,
    shared_energy_norm=False,
    beta=5000.0,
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
    _wm_loss = 0.0
    ##################################################
    sum_loss = torch.tensor(0.0, device=device)
    sum_wm_loss = torch.tensor(0.0, device=device)

    for _ in range(batch_size):
        demands = gen_instance(n_nodes, device)
        pyg_data = gen_pyg_data(demands, device)

        # --- Real Experience ---
        heu_vec, logZs = model(pyg_data, return_logZ=True)
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS
        
        # Assume Z_out_dim=1
        if isinstance(logZs, tuple):
             logZ = logZs[0]
        elif isinstance(logZs, torch.Tensor) and logZs.numel() > 1:
             logZ = logZs[0]
        else:
             logZ = logZs
             
        if isinstance(logZ, torch.Tensor) and logZ.ndim > 0:
             logZ = logZ.reshape([])

        sampler = PolicySampler(demands, n_ants=n_ants, heuristic=heu_mat, device=device)

        objs, log_probs, sols = sampler.sample(invtemp=invtemp, return_sol=True)
        baseline = objs.mean() if shared_energy_norm else torch.tensor(0.0, device=device)

        forward_flow = log_probs.sum(0) + logZ.expand(n_ants)
        backward_flow = calculate_log_pb_uniform(sols.T) + (objs - baseline).detach() * beta
        tb_loss = torch.pow(forward_flow - backward_flow, 2).mean()
        sum_loss += tb_loss
        
        # World Model Update
        pred_rewards = world_model(pyg_data, sols.T)
        wm_loss = F.mse_loss(pred_rewards, objs.detach().float())
        sum_wm_loss += wm_loss

        ##################################################
        # Wandb
        if use_wandb:
            _train_mean_cost += (-baseline).item()
            _train_min_cost += (-objs).min().item()
            _wm_loss += wm_loss.item()

            normed_heumat = heu_mat / heu_mat.sum(dim=1, keepdim=True)
            entropy = -(normed_heumat * torch.log(normed_heumat)).sum(dim=1).mean()
            _train_entropy += entropy.item()

            _logZ_mean += logZ
        ##################################################
        
        # --- Planning (Imaginary Experience) ---
        for _ in range(planning_steps):
            with torch.no_grad():
                # Sample imaginary trajectories
                _, log_probs_imag, sols_imag = sampler.sample(invtemp=invtemp, return_sol=True)
                
                # Predict rewards using World Model
                pred_objs_imag = world_model(pyg_data, sols_imag.T)
            
            # Calculate Loss using Predicted Rewards
            baseline_imag = pred_objs_imag.mean() if shared_energy_norm else torch.tensor(0.0, device=device)
            
            forward_flow_imag = log_probs_imag.sum(0) + logZ.expand(n_ants) 
            backward_flow_imag = calculate_log_pb_uniform(sols_imag.T) + (pred_objs_imag - baseline_imag).detach() * beta
            tb_loss_imag = torch.pow(forward_flow_imag - backward_flow_imag, 2).mean()
            
            sum_loss += tb_loss_imag

    sum_loss = sum_loss / (batch_size * (1 + planning_steps))
    sum_wm_loss /= batch_size
    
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
    if use_wandb:
        wandb.log(
            {
                "train_mean_cost": _train_mean_cost / batch_size,
                "train_min_cost": _train_min_cost / batch_size,
                "train_entropy": _train_entropy / batch_size,
                "train_loss": sum_loss.item(),
                "wm_loss": sum_wm_loss.item(),
                "invtemp": invtemp,
                "logZ": _logZ_mean.item() / batch_size,
                "beta": beta,
            },
            step=it,
        )
    ##################################################


def infer_instance(model, instance, n_ants, device):
    model.eval()
    demands = instance
    pyg_data = gen_pyg_data(demands, device)
    n = demands.size(0)

    heu_vec = model(pyg_data)
    heu_mat = model.reshape(pyg_data, heu_vec) + EPS

    sampler = PolicySampler(demands, n_ants=n_ants, heuristic=heu_mat, device=device)

    objs, _ = sampler.sample()
    baseline = objs.mean().item()
    best_sample_obj = objs.max().item()

    return np.array([baseline, best_sample_obj])


def train_epoch(
    n_nodes,
    n_ants,
    epoch,
    steps_per_epoch,
    net,
    optimizer,
    world_model,
    wm_optimizer,
    batch_size,
    device,
    invtemp=1.0,
    shared_energy_norm=False,
    beta=5000.0,
    planning_steps=5,
    use_wandb=False,
):
    for i in tqdm(range(steps_per_epoch), desc="Train", dynamic_ncols=True):
        it = (epoch - 1) * steps_per_epoch + i
        train_instance(
            net, optimizer, world_model, wm_optimizer, batch_size, n_nodes, n_ants, device, invtemp, shared_energy_norm, beta, it, planning_steps, use_wandb
        )


@torch.no_grad()
def validation(val_list, n_ants, net, epoch, steps_per_epoch, device, use_wandb=False):
    stats = []
    for _, instance in tqdm(enumerate(val_list)):
        stats.append(infer_instance(net, instance, n_ants, device))
    avg_stats = [i.item() for i in np.stack(stats).mean(0)]

    ##################################################
    print(f"epoch {epoch}:", avg_stats)
    # Wandb
    if use_wandb:
        wandb.log(
            {
                "val_baseline": -avg_stats[0],
                "val_best_sample_cost": -avg_stats[1],
                "epoch": epoch,
            },
            step=epoch * steps_per_epoch,
        )
    ##################################################

    return avg_stats[1] # Best sample obj


def train(
        n_nodes,
        n_ants,
        n_val_ants,
        steps_per_epoch,
        epochs,
        device,
        lr=1e-4,
        batch_size=3,
        val_size=None,
        val_interval=5,
        pretrained=None,
        savepath="../pretrained/bpp_dyna_only",
        run_name="",
        invtemp_schedule_params=(0.8, 1.0, 5),
        shared_energy_norm=False,
        beta_schedule_params=(5, 50, 5),
        planning_steps=5,
        use_wandb=False,
    ):
    savepath = os.path.join(savepath, str(n_nodes), run_name)
    os.makedirs(savepath, exist_ok=True)

    net = Net(gfn=True, Z_out_dim=1).to(device)
    world_model = WorldModel().to(device)
    
    if pretrained is not None:
        net.load_state_dict(torch.load(pretrained, map_location=device))
    
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    wm_optimizer = torch.optim.AdamW(world_model.parameters(), lr=lr)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr * 0.1)
    wm_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(wm_optimizer, epochs, eta_min=lr * 0.1)

    val_list = load_val_dataset(n_nodes, device)
    val_list = val_list[:(val_size or len(val_list))]

    best_result = validation(val_list, n_val_ants, net, 0, steps_per_epoch, device, use_wandb)

    sum_time = 0
    for epoch in range(1, epochs + 1):
        # Heatmap Inverse Temperature Schedule
        invtemp_min, invtemp_max, invtemp_flat_epochs = invtemp_schedule_params
        invtemp = invtemp_min + (invtemp_max - invtemp_min) * min((epoch - 1) / (epochs - invtemp_flat_epochs), 1.0)

        # Beta Schedule
        beta_min, beta_max, beta_flat_epochs = beta_schedule_params
        if epochs - beta_flat_epochs <= 1:
            beta = beta_max
        else:
            beta = beta_min + (beta_max - beta_min) * min(math.log(epoch) / math.log(epochs - beta_flat_epochs), 1.0)

        start = time.time()
        train_epoch(
            n_nodes,
            n_ants,
            epoch,
            steps_per_epoch,
            net,
            optimizer,
            world_model,
            wm_optimizer,
            batch_size,
            device,
            invtemp,
            shared_energy_norm,
            beta,
            planning_steps,
            use_wandb,
        )
        sum_time += time.time() - start

        if epoch % val_interval == 0:
            curr_result = validation(val_list, n_val_ants, net, epoch, steps_per_epoch, device, use_wandb)
            if curr_result > best_result:
                torch.save(net.state_dict(), os.path.join(savepath, "best.pt"))
                best_result = curr_result

            torch.save(net.state_dict(), os.path.join(savepath, f"{epoch}.pt"))
            torch.save(world_model.state_dict(), os.path.join(savepath, f"wm_{epoch}.pt"))

        scheduler.step()
        wm_scheduler.step()

    print('total training duration:', sum_time)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=120, help="Problem scale")
    parser.add_argument("-l", "--lr", metavar='η', type=float, default=3e-4, help="Learning rate")
    parser.add_argument("-d", "--device", type=str,
                        default=("cuda:0" if torch.cuda.is_available() else "cpu"), 
                        help="The device to train NNs")
    parser.add_argument("-p", "--pretrained", type=str, default=None, help="Path to pretrained model")
    parser.add_argument("-a", "--ants", type=int, default=30, help="Number of ants")
    parser.add_argument("-va", "--val_ants", type=int, default=100, help="Number of ants for validation")
    parser.add_argument("-b", "--batch_size", type=int, default=5, help="Batch size")
    parser.add_argument("-s", "--steps", type=int, default=20, help="Steps per epoch")
    parser.add_argument("-e", "--epochs", type=int, default=20, help="Epochs to run")
    parser.add_argument("-t", "--val_size", type=int, default=10, help="Number of instances for validation")
    parser.add_argument("-o", "--output", type=str, default="../pretrained/bpp_dyna_only",
                        help="The directory to store checkpoints")
    parser.add_argument("--val_interval", type=int, default=5, help="The interval to validate model")
    ### Logging
    parser.add_argument("--disable_wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--run_name", type=str, default="", help="Run name")
    ### invtemp
    parser.add_argument("--invtemp_min", type=float, default=1.0, help='Inverse temperature min for GFACS')
    parser.add_argument("--invtemp_max", type=float, default=1.0, help='Inverse temperature max for GFACS')
    parser.add_argument("--invtemp_flat_epochs", type=int, default=5, help='Inverse temperature glat rpochs for GFACS')
    ### GFACS
    parser.add_argument("--beta_min", type=float, default=None, help='Beta min for GFACS')
    parser.add_argument("--beta_max", type=float, default=None, help='Beta max for GFACS')
    parser.add_argument("--beta_flat_epochs", type=int, default=5, help='Beta flat epochs for GFACS')
    parser.add_argument("--disable_shared_energy_norm", action='store_true', help='Disable shared energy normalization for GFACS')
    ### Dyna
    parser.add_argument("--planning_steps", type=int, default=5, help="Number of planning steps (imaginary trajectories)")
    ### Seed
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    args = parser.parse_args()

    if args.beta_min is None:
        beta_min_map = {120: 500, 250: 500, 500: 500}
        args.beta_min = beta_min_map.get(args.nodes, 500)
    if args.beta_max is None:
        beta_max_map = {120: 5000, 250: 5000, 500: 5000}
        args.beta_max = beta_max_map.get(args.nodes, 5000)

    DEVICE = args.device if torch.cuda.is_available() else "cpu"
    USE_WANDB = not args.disable_wandb

    # seed everything
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    ##################################################
    # wandb
    run_name = f"[{args.run_name}]" if args.run_name else ""
    run_name += f"bpp{args.nodes}_sd{args.seed}_dyna_only"
    pretrained_name = (
        args.pretrained.replace("../pretrained/bpp/", "").replace("/", "_").replace(".pt", "")
        if args.pretrained is not None else None
    )
    run_name += f"{'' if pretrained_name is None else '_fromckpt-'+pretrained_name}"
    if USE_WANDB:
        wandb.init(project="gfacs-bpp-dyna-only", name=run_name)
        wandb.config.update(args)
        wandb.config.update({"T": T, "model": "GFACS-Dyna-Only"})
    ##################################################

    train(
        args.nodes,
        args.ants,
        args.val_ants,
        args.steps,
        args.epochs,
        DEVICE,
        lr=args.lr,
        batch_size=args.batch_size,
        val_size=args.val_size,
        val_interval=args.val_interval,
        pretrained=args.pretrained,
        savepath=args.output,
        run_name=run_name,
        invtemp_schedule_params=(args.invtemp_min, args.invtemp_max, args.invtemp_flat_epochs),
        shared_energy_norm=(not args.disable_shared_energy_norm),
        beta_schedule_params=(args.beta_min, args.beta_max, args.beta_flat_epochs),
        planning_steps=args.planning_steps,
        use_wandb=USE_WANDB,
    )
