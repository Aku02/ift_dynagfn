import torch
import matplotlib.pyplot as plt
import numpy as np
import os
from aco import ACO
from net import Net
from utils import gen_instance, gen_pyg_data

def draw_bins(demands, solution, filename="bpp_solution.png"):
    """
    Draws the bin packing solution.
    demands: tensor of item sizes (including 0 at index 0)
    solution: tensor or list of indices representing the tour (0 is separator)
    """
    bins = []
    current_bin = []
    
    # solution includes 0s as separators.
    # demands[0] is 0 (dummy).
    
    # Remove leading/trailing zeros for processing if needed, but the loop handles it.
    # The solution from ACO usually starts with 0.
    
    for idx in solution:
        idx = int(idx)
        if idx == 0:
            if current_bin:
                bins.append(current_bin)
                current_bin = []
        else:
            current_bin.append(demands[idx].item())
    
    if current_bin:
        bins.append(current_bin)
        
    n_bins = len(bins)
    if n_bins == 0:
        print("No bins found in solution.")
        return

    # Plot
    fig, ax = plt.subplots(figsize=(max(4, n_bins * 0.5), 6))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(demands)))
    
    for i, bin_items in enumerate(bins):
        y_offset = 0
        for item_size in bin_items:
            # We can try to map item size to color or just random
            ax.bar(i, item_size, bottom=y_offset, width=0.8, edgecolor='black', alpha=0.8)
            y_offset += item_size
            
        # Draw capacity line
        ax.hlines(1.0, i-0.4, i+0.4, colors='r', linestyles='dashed')
        
    ax.set_xlim(-0.5, n_bins - 0.5)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Bin ID")
    ax.set_ylabel("Capacity Usage")
    ax.set_title(f"Bin Packing Solution ({n_bins} bins)")
    
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Saved visualization to {filename}")
    plt.close()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=120, help="Problem scale")
    parser.add_argument("-p", "--path", type=str, default=None, help="Path to checkpoint file")
    parser.add_argument("-n", "--n_ants", type=int, default=10, help="Number of ants")
    parser.add_argument("-o", "--output", type=str, default="bpp_vis.png", help="Output image file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    torch.manual_seed(args.seed)
    
    # Generate one instance
    demands = gen_instance(args.nodes, DEVICE)
    pyg_data = gen_pyg_data(demands, DEVICE)
    
    # Load Model
    if args.path is not None and os.path.exists(args.path):
        net = Net(gfn=True, Z_out_dim=1).to(DEVICE) # Assuming Z_out_dim=1 for now, or check args
        # Note: If the model was trained with guided_exploration, Z_out_dim might be 2.
        # We'll try loading with strict=False or just try 1.
        # Let's assume Z_out_dim=1 unless we know otherwise. 
        # Actually, let's try to load and if it fails, try 2.
        try:
            net.load_state_dict(torch.load(args.path, map_location=DEVICE))
        except RuntimeError:
            net = Net(gfn=True, Z_out_dim=2).to(DEVICE)
            net.load_state_dict(torch.load(args.path, map_location=DEVICE))
            
        net.eval()
        heu_vec = net(pyg_data)
        heu_mat = net.reshape(pyg_data, heu_vec) + 1e-10
    else:
        print("No model path provided or file not found. Using random heuristic.")
        heu_mat = None
        
    # Run ACO
    aco = ACO(demands, n_ants=args.n_ants, heuristic=heu_mat, device=DEVICE)
    objs, log_probs, sols = aco.sample(return_sol=True)
    
    # Pick best solution
    best_idx = objs.argmax()
    best_sol = sols[:, best_idx]
    best_obj = objs[best_idx]
    
    print(f"Best Fitness: {best_obj.item()}")
    
    # Visualize
    draw_bins(demands, best_sol, args.output)

if __name__ == "__main__":
    main()
