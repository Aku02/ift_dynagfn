import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------------
# Load CSVs
# -------------------------------------------------------
baseline = pd.read_csv("batch_test_results_baseline.csv")
dyna = pd.read_csv("batch_test_results_dyna.csv")

# Make sure model labels appear in legend
baseline["model"] = "baseline"
dyna["model"] = "dyna"

# Combine for plotting
df = pd.concat([baseline, dyna], ignore_index=True)

# -------------------------------------------------------
# Unique node sizes
# -------------------------------------------------------
node_sizes = sorted(df["nodes"].unique())

# -------------------------------------------------------
# Plot 1: avg_cost vs T
# -------------------------------------------------------
plt.figure(figsize=(10,6))

for n in node_sizes:
    sub = df[df["nodes"] == n]
    
    # Plot baseline
    sub_baseline = sub[sub["model"] == "baseline"]
    plt.plot(
        sub_baseline["T"], 
        sub_baseline["avg_cost"], 
        linestyle="-", 
        label=f"baseline - {n} nodes"
    )
    
    # Plot dyna
    sub_dyna = sub[sub["model"] == "dyna"]
    plt.plot(
        sub_dyna["T"], 
        sub_dyna["avg_cost"], 
        linestyle="--", 
        label=f"dyna - {n} nodes"
    )

plt.xlabel("ACO Iteration T")
plt.ylabel("Average Cost")
plt.title("Avg Cost vs Iteration (Baseline vs Dyna)")
plt.legend()
plt.grid(True)
plt.tight_layout()
# plt.show()
plt.savefig("avg_cost_vs_T.png")

# -------------------------------------------------------
# Plot 2: avg_diversity vs T
# -------------------------------------------------------
plt.figure(figsize=(10,6))

for n in node_sizes:
    sub = df[df["nodes"] == n]
    
    # baseline
    sub_baseline = sub[sub["model"] == "baseline"]
    plt.plot(
        sub_baseline["T"], 
        sub_baseline["avg_diversity"], 
        linestyle="-", 
        label=f"baseline - {n} nodes"
    )
    
    # dyna
    sub_dyna = sub[sub["model"] == "dyna"]
    plt.plot(
        sub_dyna["T"], 
        sub_dyna["avg_diversity"], 
        linestyle="--", 
        label=f"dyna - {n} nodes"
    )

plt.xlabel("ACO Iteration T")
plt.ylabel("Average Diversity")
plt.title("Avg Diversity vs Iteration (Baseline vs Dyna)")
plt.legend()
plt.grid(True)
plt.tight_layout()
# plt.show()
plt.savefig("avg_diversity_vs_T.png")