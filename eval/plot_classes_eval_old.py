#!.venv/bin/python

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

experiment_name = "cfg_guided"
out_path = f"results/blast/cfg/{experiment_name}_success_vs_lambda.png"

# for bar plot with succes rates 
def plot_success_rates(path_csv, x_label = str):

    # load data 
    df = pd.read_csv(path_csv)

    # the lambda values, sorted (groups on x-axis)
    lams = sorted(df["lam"].unique())

    # define x range
    x = np.arange(len(lams))

    # define protein familues ...
    families = sorted(df["target_family"].unique())

    # plot styling
    colors = ["skyblue", "purple", "orange"]
    bar_width = 0.30
    fig, ax = plt.subplots(figsize=(9, 5))

    # bar plot for each family
    for i, fam in enumerate(families):
            
        # keep only this family's rows
        sub = df[df["target_family"] == fam].set_index("lam")

        # puy the rows in the same lambda order for every family
        sub = sub.reindex(lams)

        # offset each familys bars so they sit side by side
        offset = (i - (len(families) - 1) / 2) * bar_width

        # use wilson-free for error bar to keep between 0 and 1
        p, n = sub["success_rate"], sub["n_generated"]

        # and does not collapse to zero width when p = 1
        z = 1.96
        centre = (p + z**2 / (2*n)) / (1 + z**2 / n)
        half = (z / (1 + z**2 / n)) * np.sqrt(p*(1 - p)/n + z**2 / (4*n**2))
        lo, hi = centre - half, centre + half

        # plot the bar with offset and error bar
        ax.bar(x + offset, p, width=bar_width,
                label=f"Family {fam}", color=colors[i % len(colors)],
                yerr=[p - lo, hi - p], capsize=3)


    # Adding labels and title
    ax.set_ylim(0, 1) # from 0 to 1 since proportion
    ax.set_xticks(x)
    ax.set_xticklabels(lams)
    ax.set_xlabel(x_label)
    ax.set_ylabel('BLAST success rate')
    ax.set_title(f"Fraction of generated sequences whose best BLAST hit "
                 f"is the target family (n={int(df['n_generated'].iloc[0])} each)")
    
    # plotting line for what we expect by chance (1/3)
    ax.axhline(1/3, ls="--", c="grey", lw=1, label="chance (1/3)")
    
    ax.legend(title="Target family")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(out_path, dpi = 150)
    plt.show()

plot_success_rates(path_csv = "results/blast/cfg/all_summaries.csv",
                   x_label = "Guidance strength, w")