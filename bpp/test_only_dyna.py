import os
import random
import time

from tqdm import tqdm
import numpy as np
import pandas as pd
import torch

from net import Net
from policy_sampler import PolicySampler
from utils import load_test_dataset

EPS = 1e-10


@torch.no_grad()
def infer_instance(model, instance, n_ants, device):
    if model is not None:
        model.eval()
        demands = instance
        pyg_data = gen_pyg_data(demands, device)
        heu_vec = model(pyg_data)
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    else:
        demands = instance
        heu_mat = None

    sampler = PolicySampler(demands, n_ants=n_ants, heuristic=heu_mat, device=device)

    start_time = time.time()
    objs, _, sols = sampler.sample(return_sol=True)
    elapsed_time = time.time() - start_time
    
    avg_cost = objs.mean().item()
    best_cost = objs.min().item()
    
    # Diversity
    edge_sets = []
    _sols = sols.T.cpu().numpy()
    for _p in _sols:
        edge_sets.append(set(zip(_p[:-1], _p[1:])))

    jaccard_sum = 0
    if len(edge_sets) > 1:
        from itertools import combinations
        for i, j in combinations(range(len(edge_sets)), 2):
            jaccard_sum += len(edge_sets[i] & edge_sets[j]) / len(edge_sets[i] | edge_sets[j])
        diversity = 1 - jaccard_sum / (len(edge_sets) * (len(edge_sets) - 1) / 2)
    else:
        diversity = 0.0

    return avg_cost, best_cost, diversity, elapsed_time


@torch.no_grad()
def test(dataset, model, n_ants, device):
    sum_avg_cost = 0
    sum_best_cost = 0
    sum_diversity = 0
    sum_time = 0
    
    for instance in tqdm(dataset, dynamic_ncols=True):
        avg_c, best_c, div, t = infer_instance(model, instance, n_ants, device)
        sum_avg_cost += avg_c
        sum_best_cost += best_c
        sum_diversity += div
        sum_time += t
        
    n = len(dataset)
    return sum_avg_cost / n, sum_best_cost / n, sum_diversity / n, sum_time / n


def main(ckpt_path, n_nodes, size=None, n_ants=100, seed=0):
    test_list = load_test_dataset(n_nodes, DEVICE)
    test_list = test_list[:(size or len(test_list))]

    print("problem scale:", n_nodes)
    print("checkpoint:", ckpt_path)
    print("number of instances:", size)
    print("device:", 'cpu' if DEVICE == 'cpu' else DEVICE+"+cpu" )
    print("n_ants:", n_ants)
    print("seed:", seed)

    if ckpt_path is not None:
        state_dict = torch.load(ckpt_path, map_location=DEVICE)
        # Auto-detect Z_out_dim
        if 'Z_net.2.weight' in state_dict:
            z_out_dim = state_dict['Z_net.2.weight'].shape[0]
            print(f"Auto-detected Z_out_dim: {z_out_dim}")
        else:
            z_out_dim = 1
            print(f"Z_net not found in checkpoint, defaulting to Z_out_dim: {z_out_dim}")

        net = Net(gfn=True, Z_out_dim=z_out_dim).to(DEVICE)
        net.load_state_dict(state_dict)
    else:
        net = None
        
    avg_cost, best_cost, diversity, duration = test(test_list, net, n_ants, DEVICE)
    
    print('average inference time: ', duration)
    print(f"Avg Cost: {avg_cost}, Best Cost: {best_cost}, Diversity: {diversity}")

    # Save result
    filename = os.path.splitext(os.path.basename(ckpt_path))[0] if ckpt_path is not None else 'none'
    dirname = os.path.dirname(ckpt_path) if ckpt_path is not None else f'../pretrained/bpp_dyna_only/{n_nodes}/no_model'
    os.makedirs(dirname, exist_ok=True)

    result_filename = f"test_result_ckpt{filename}-bpp{n_nodes}-ninst{size}-nants{n_ants}-seed{seed}"
    result_file = os.path.join(dirname, result_filename + ".txt")
    with open(result_file, "w") as f:
        f.write(f"problem scale: {n_nodes}\n")
        f.write(f"checkpoint: {ckpt_path}\n")
        f.write(f"number of instances: {len(test_list)}\n")
        f.write(f"device: {'cpu' if DEVICE == 'cpu' else DEVICE+'+cpu'}\n")
        f.write(f"n_ants: {n_ants}\n")
        f.write(f"seed: {seed}\n")
        f.write(f"average inference time: {duration}\n")
        f.write(f"Avg Cost: {avg_cost}, Best Cost: {best_cost}, Diversity: {diversity}\n")

    results = pd.DataFrame(columns=['avg_cost', 'best_cost', 'diversity'])
    results.loc[0] = [avg_cost, best_cost, diversity]
    results.to_csv(os.path.join(dirname, result_filename + ".csv"), index=False)


if __name__ == "__main__":
    import argparse
    from utils import gen_pyg_data

    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=120, help="Problem scale")
    parser.add_argument("-p", "--path", type=str, default=None, help="Path to checkpoint file")
    parser.add_argument("-n", "--n_ants", type=int, default=100, help="Number of ants")
    parser.add_argument("-d", "--device", type=str,
                        default=("cuda:0" if torch.cuda.is_available() else "cpu"), 
                        help="The device to train NNs")
    parser.add_argument("-s", "--size", type=int, default=None, help="Number of instances to test")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--disable_guided_exp", action='store_true', help='Disable guided exploration (Z_out_dim=1)')
    args = parser.parse_args()

    DEVICE = args.device if torch.cuda.is_available() else 'cpu'

    # seed everything
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.path is not None and not os.path.isfile(args.path):
        print(f"Checkpoint file '{args.path}' not found!")
        exit(1)

    main(
        args.path,
        args.nodes,
        args.size,
        args.n_ants,
        args.seed
    )
