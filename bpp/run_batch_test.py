import argparse
import os
import pandas as pd
import subprocess
import sys

def run_test(nodes, model_path, n_ants, n_iter, device, seed):
    """
    Runs test.py for a specific node size and returns the output CSV path.
    """
    print(f"Running test for nodes={nodes}...")
    cmd = [
        sys.executable, "test.py",
        "--nodes", str(nodes),
        "--n_ants", str(n_ants),
        "--n_iter", str(n_iter),
        "--device", device,
        "--seed", str(seed)
    ]
    if model_path:
        cmd.extend(["--path", model_path])
    
    # We need to capture the output directory to find the result CSV.
    # test.py saves to dirname(args.path) or ../pretrained/bpp/{nodes}/no_model
    # The filename is test_result_ckpt{filename}-bpp{nodes}-...
    
    # Let's run it.
    subprocess.check_call(cmd)
    
    # Construct expected CSV path
    if model_path:
        filename = os.path.splitext(os.path.basename(model_path))[0]
        dirname = os.path.dirname(model_path)
    else:
        filename = 'none'
        dirname = f'../pretrained/bpp/{nodes}/no_model'
        
    # We need to match the size arg in test.py. 
    # test.py defaults size to len(dataset). 
    # We didn't pass --size, so it uses all.
    # We need to know the size to construct the filename?
    # Actually, test.py constructs the filename using args.size.
    # If we don't pass --size, we don't know exactly what it used unless we check the dataset size.
    # But we can look for the most recently created csv in that directory?
    # Or we can just pass --size explicitly to be sure.
    
    return dirname, filename

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[120, 250, 500], help="List of node sizes to test")
    parser.add_argument("-p", "--path", type=str, default=None, help="Path to checkpoint file (optional)")
    parser.add_argument("-n", "--n_ants", type=int, default=100, help="Number of ants")
    parser.add_argument("-i", "--n_iter", type=int, default=10, help="Number of iterations")
    parser.add_argument("-d", "--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output", type=str, default="batch_test_results.csv", help="Output aggregated CSV")
    
    args = parser.parse_args()
    
    all_results = []
    
    for size in args.sizes:
        try:
            # We pass a fixed size=100 (or whatever is in the dataset) to ensure consistency?
            # The datasets seem to have 100 instances (from utils.py).
            # Let's pass --size 100 explicitly.
            
            cmd = [
                sys.executable, "test.py",
                "--nodes", str(size),
                "--n_ants", str(args.n_ants),
                "--n_iter", str(args.n_iter),
                "--device", args.device,
                "--seed", str(args.seed),
                "--size", "100" 
            ]
            if args.path:
                cmd.extend(["--path", args.path])
            
            print(f"Running: {' '.join(cmd)}")
            subprocess.check_call(cmd)
            
            # Find the result CSV
            if args.path:
                filename = os.path.splitext(os.path.basename(args.path))[0]
                dirname = os.path.dirname(args.path)
            else:
                filename = 'none'
                dirname = f'../pretrained/bpp/{size}/no_model'
            
            result_filename = f"test_result_ckpt{filename}-bpp{size}-ninst100-nants{args.n_ants}-niter{args.n_iter}-seed{args.seed}.csv"
            csv_path = os.path.join(dirname, result_filename)
            
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                # Add metadata
                df['nodes'] = size
                df['model'] = filename
                all_results.append(df)
            else:
                print(f"Warning: Could not find result CSV at {csv_path}")
                
        except Exception as e:
            print(f"Error running test for size {size}: {e}")
            
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        final_df.to_csv(args.output, index=False)
        print(f"Aggregated results saved to {args.output}")
        print(final_df)
    else:
        print("No results collected.")

if __name__ == "__main__":
    main()
