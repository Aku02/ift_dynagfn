import argparse
import os
import pandas as pd
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[120, 250, 500], help="List of node sizes to test")
    parser.add_argument("--n_ants", type=int, default=100, help="Number of ants")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output", type=str, default="batch_test_dyna_results.csv", help="Output aggregated CSV")
    parser.add_argument("--ckpt_root", type=str, default="../pretrained/bpp_dyna_only", help="Root directory for checkpoints")
    parser.add_argument("--disable_guided_exp", action='store_true', help='Disable guided exploration (Z_out_dim=1)')
    
    args = parser.parse_args()
    
    all_results = []
    
    for size in args.sizes:
        try:
            # # Construct expected checkpoint path
            # # Assuming structure: {ckpt_root}/{size}/bpp{size}_sd{seed}_dyna_only/best.pt
            # # If seed matches. If not, we might need to search.
            # # Let's try to find a best.pt in the size directory.
            
            # size_dir = os.path.join(args.ckpt_root, str(size))
            # ckpt_path = None
            
            # if os.path.exists(size_dir):
            #     # Look for subdirectories
            #     for run_dir in os.listdir(size_dir):
            #         if run_dir.startswith(f"bpp{size}") and "dyna_only" in run_dir:
            #             candidate = os.path.join(size_dir, run_dir, "best.pt")
            #             if os.path.exists(candidate):
            #                 ckpt_path = candidate
            #                 break
            ckpt_path = args.ckpt_root
            
            if not ckpt_path:
                print(f"Warning: No checkpoint found for size {size} in {size_dir}")
                continue

            print(f"Testing size {size} with checkpoint {ckpt_path}")

            cmd = [
                sys.executable, "test_only_dyna.py",
                "--nodes", str(size),
                "--n_ants", str(args.n_ants),
                "--device", args.device,
                "--seed", str(args.seed),
                "--path", ckpt_path,
                "--size", "100" # Use 100 instances
            ]
            
            if args.disable_guided_exp:
                cmd.append("--disable_guided_exp")
            
            print(f"Running: {' '.join(cmd)}")
            subprocess.check_call(cmd)
            
            # Find the result CSV
            # test_only_dyna.py saves to dirname(ckpt_path)
            dirname = os.path.dirname(ckpt_path)
            filename = os.path.splitext(os.path.basename(ckpt_path))[0]
            
            result_filename = f"test_result_ckpt{filename}-bpp{size}-ninst100-nants{args.n_ants}-seed{args.seed}.csv"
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
