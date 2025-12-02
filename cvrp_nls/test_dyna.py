import os
import random
import time

from tqdm import tqdm
import numpy as np
import pandas as pd
import torch

from net import NetDyna
from policy_sampler import PolicySampler
from utils import load_test_dataset

from typing import Tuple, List


EPS = 1e-10


def validate_route(distance: torch.Tensor, demands: torch.Tensor, routes: List[torch.Tensor]) -> Tuple[bool, float]:
    length = 0.0
    valid = True
    visited = {0}
    for r in routes:
        d = demands[r].sum().item()
        if d>1.000001:
            valid = False
        length += distance[r[:-1], r[1:]].sum().item()
        for i in r:
            i = i.item()
            if i<0 or i>=distance.size(0):
                valid = False
            else:
                visited.add(i)  # type: ignore
    if len(visited) != distance.size(0):
        valid = False
    return valid, length


def get_subroutes(route, end_with_zero = True):
    x = torch.nonzero(route == 0).flatten()
    subroutes = []
    for i, j in zip(x, x[1:]):
        if j - i > 1:
            if end_with_zero:
                j = j + 1
            subroutes.append(route[i: j])
    return subroutes


@torch.no_grad()
def infer_instance(model, pyg_data, demands, distances, positions, n_ants, k_sparse):
    if model is not None:
        model.eval()
        heu_vec, _ = model(pyg_data) # NetDyna returns heu, x_emb
        heu_mat = model.reshape(pyg_data, heu_vec) + EPS
    else:
        heu_mat = None

    sampler = PolicySampler(
        distances=distances.cpu(),
        demand=demands.cpu(),
        n_ants=n_ants,
        heuristic=heu_mat.cpu() if heu_mat is not None else heu_mat,
        device="cpu",
    )

    start_time = time.time()
    costs, _, paths = sampler.sample()
    elapsed_time = time.time() - start_time
    
    # Calculate metrics
    avg_cost = costs.mean().item()
    best_cost = costs.min().item()
    
    # Diversity
    # Pairwise Jaccard similarity between paths (adapted from ACO.run)
    from itertools import combinations
    edge_sets = []
    _paths = paths.T.cpu().numpy()
    for _p in _paths:
        edge_sets.append(set(map(frozenset, zip(_p[:-1], _p[1:]))))

    jaccard_sum = 0
    if len(edge_sets) > 1:
        for i, j in combinations(range(len(edge_sets)), 2):
            jaccard_sum += len(edge_sets[i] & edge_sets[j]) / len(edge_sets[i] | edge_sets[j])
        diversity = 1 - jaccard_sum / (len(edge_sets) * (len(edge_sets) - 1) / 2)
    else:
        diversity = 0.0

    # Validate best solution
    best_idx = costs.argmin()
    best_path = paths[:, best_idx]
    subroutes = get_subroutes(best_path)
    valid, length = validate_route(distances.cpu(), demands.cpu(), subroutes)
    
    if not valid:
        print("Warning: Invalid solution found.")
    
    return avg_cost, best_cost, diversity, elapsed_time


@torch.no_grad()
def test(dataset, model, n_ants, k_sparse):
    sum_avg_cost = 0
    sum_best_cost = 0
    sum_diversity = 0
    sum_time = 0
    
    for pyg_data, demands, distances, positions in tqdm(dataset, dynamic_ncols=True):
        avg_c, best_c, div, t = infer_instance(
            model, pyg_data, demands, distances, positions, n_ants, k_sparse
        )
        sum_avg_cost += avg_c
        sum_best_cost += best_c
        sum_diversity += div
        sum_time += t
        
    n = len(dataset)
    return sum_avg_cost / n, sum_best_cost / n, sum_diversity / n, sum_time / n


def main(ckpt_path, n_nodes, k_sparse, device, tam=False, size=None, n_ants=100, seed=0):
    test_list = load_test_dataset(n_nodes, k_sparse, device, tam)
    test_list = test_list[:(size or len(test_list))]

    print("problem scale:", n_nodes)
    print("checkpoint:", ckpt_path)
    print("number of instances:", size)
    print("device:", 'cpu' if device == 'cpu' else device+"+cpu" )
    print("n_ants:", n_ants)
    print("seed:", seed)

    if ckpt_path is not None:
        # NetDyna
        net = NetDyna(gfn=True, Z_out_dim=1).to(device)
        # net = NetDyna(gfn=True, Z_out_dim=2 if guided_exploration else 1).to(device)
        net.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        net = None
        
    avg_cost, best_cost, diversity, duration = test(test_list, net, n_ants, k_sparse)
    
    print('average inference time: ', duration)
    print(f"Avg Cost: {avg_cost}, Best Cost: {best_cost}, Diversity: {diversity}")

    # Save result
    filename = os.path.splitext(os.path.basename(ckpt_path))[0] if ckpt_path is not None else 'none'
    dirname = os.path.dirname(ckpt_path) if ckpt_path is not None else f'../pretrained/cvrp_dyna/{n_nodes}/no_model'
    os.makedirs(dirname, exist_ok=True)

    result_filename = f"test_result_ckpt{filename}-cvrp{n_nodes}-ninst{size}-nants{n_ants}-seed{seed}_dyna200"
    result_file = os.path.join(dirname, result_filename + ".txt")
    with open(result_file, "w") as f:
        f.write(f"problem scale: {n_nodes}\n")
        f.write(f"checkpoint: {ckpt_path}\n")
        f.write(f"number of instances: {len(test_list)}\n")
        f.write(f"device: {'cpu' if device == 'cpu' else device+'+cpu'}\n")
        f.write(f"n_ants: {n_ants}\n")
        f.write(f"seed: {seed}\n")
        f.write(f"average inference time: {duration}\n")
        f.write(f"Avg Cost: {avg_cost}, Best Cost: {best_cost}, Diversity: {diversity}\n")

    results = pd.DataFrame(columns=['avg_cost', 'best_cost', 'diversity'])
    results.loc[0] = [avg_cost, best_cost, diversity]
    results.to_csv(os.path.join(dirname, result_filename + ".csv"), index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("nodes", type=int, help="Problem scale")
    parser.add_argument("-k", "--k_sparse", type=int, default=None, help="k_sparse")
    parser.add_argument("-p", "--path", type=str, default=None, help="Path to checkpoint file")
    parser.add_argument("-n", "--n_ants", type=int, default=100, help="Number of ants")
    parser.add_argument("-d", "--device", type=str,
                        default=("cuda:0" if torch.cuda.is_available() else "cpu"), 
                        help="The device to train NNs")
    parser.add_argument("-s", "--size", type=int, default=None, help="Number of instances to test")
    parser.add_argument("--tam", action="store_true", help="Use TAM dataset")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    if args.k_sparse is None:
        args.k_sparse = args.nodes // 5

    DEVICE = args.device if torch.cuda.is_available() else 'cpu'
    TAM = args.tam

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
        args.k_sparse,
        DEVICE,
        TAM,
        args.size,
        args.n_ants,
        args.seed
    )
