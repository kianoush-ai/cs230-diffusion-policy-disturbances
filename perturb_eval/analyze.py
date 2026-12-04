import pandas as pd
from scipy import stats
import numpy as np
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt


# added one extra seed later so concatenating the results
df = pd.concat([pd.read_json("results/rollouts.jsonl", lines=True), pd.read_json("results/rollouts_seed45.jsonl", lines=True)],
               ignore_index=True)



df["train_seed"] = df["ckpt_path"].str.extract(r"seed(\d+)")[0].astype(int) # add a column to extract seed number 
clean_table = df[df["timing"] == "clean"] #a table carrying the clean rollouts 
perturbed_table = df[df["timing"] != "clean"] #a table carrying the perturbed rollouts

clean_table_short = clean_table[["To", "train_seed", "Ta", "start_seed",
                                 "success_step", "max_reward", "rewards"]]

clean_table_short = clean_table_short.rename(columns={"success_step": "clean_success_step",
                              "max_reward": "clean_max_reward", "rewards": "clean_rewards"})

perturbed_table = perturbed_table.merge(clean_table_short, on=["To", "train_seed", "Ta", "start_seed"], how="left")

perturbed_table["same_before_push"] = perturbed_table.apply(
    lambda x: x["rewards"][:x["push_step"]] == x["clean_rewards"][:x["push_step"]], axis=1
)
#identifying the rollouts that are eligible for recovery analysis
# Conditions: 
   # 1. clean rollout succeeded
   # 2. perturbed rollout was pushed
   # 3. clean and perturbed rollouts are identical before the push step
perturbed_table["eligible_for_recovery"] = (
      (perturbed_table["clean_success_step"].notna()) 
      & (perturbed_table["pushed"] == True) 
      & (perturbed_table["same_before_push"] == True)
)

perturbed_table["recovered"] =  perturbed_table["success_step"].notna()


# if recovered, how much latency is added in terms of steps to success 
perturbed_table["added_latency"] = perturbed_table["success_step"] - perturbed_table["clean_success_step"]

# the rewards from the push step onward
def post_push_max(rewards, push_step):
    post_reward = rewards[push_step:]          
    return max(post_reward) if len(post_reward) > 0 else None

perturbed_table["post_max_reward"] = perturbed_table.apply(
    lambda x: post_push_max(x["rewards"], x["push_step"]), axis=1)

perturbed_table["clean_post_max_reward"] = perturbed_table.apply(
    lambda x: post_push_max(x["clean_rewards"], x["push_step"]), axis=1)

perturbed_table["score_drop"] = perturbed_table["clean_post_max_reward"] - perturbed_table["post_max_reward"]


# defining extra tables/columns
# 1. eligible table: the rollouts that are eligible for recovery analysis
# 2. Adding a column to perturbed table to indicate whether the clean rollout passed or failed
# 3. pushed_rows: rows that were pushed and identical to their associated clean rollout before the push
eligible = perturbed_table[perturbed_table["eligible_for_recovery"]]
perturbed_table["clean_passed"] = perturbed_table["clean_success_step"].notna()
pushed_rows = perturbed_table[perturbed_table["pushed"] & perturbed_table["same_before_push"]]

# collecting results for each specific scenario keys ["To", "train_seed", "Ta", "push_mag", "timing"]
attributes = ["To", "train_seed", "Ta", "push_mag", "timing"]
recovery_table = eligible.groupby(attributes).agg(
    recovery_rate=("recovered", "mean"),
    number_eligible=("recovered", "size")).reset_index()

# recovery delay per scenario 
recovered_rows = eligible[eligible["recovered"]]
recovery_delay_table = recovered_rows.groupby(attributes).agg(
    mean_recovery_delay=("added_latency", "mean"),
    std_recovery_delay=("added_latency", "std"),
    median_recovery_delay=("added_latency", "median")).reset_index()

print(pushed_rows.groupby(["push_mag", "clean_passed"])["score_drop"].mean())
print(eligible.groupby("push_mag")["recovered"].mean())
print(pushed_rows.groupby("push_mag").apply(
    lambda x: (x["coverage_after"] > x["coverage_before"]).mean()))
print(pushed_rows.groupby(["push_mag", "clean_passed"])["recovered"].mean())

# percentage of rollouts that are pushed and have the same rewards before the push step
print("The percentage of rollouts that are pushed and have the same rewards before the push step:")
print(perturbed_table[perturbed_table["pushed"]]["same_before_push"].mean())

#score drop per policy and push magnitude separately for clean rollouts that passed and failed
score_drop_table = pushed_rows.groupby(attributes + ["clean_passed"]).agg(
    mean_score_drop=("score_drop", "mean"),
    std_score_drop=("score_drop", "std"),
    size_of_drop=("score_drop", "size")).reset_index()

# combining the recovery rate for each scenario across 4 seeds with 95% confidence interval
attributes_no_seeds = ["To", "Ta", "push_mag", "timing"]
recovery_table_combined_seed = recovery_table.groupby(attributes_no_seeds).agg(
    mean_recovery=("recovery_rate", "mean"),
    std_recovery=("recovery_rate", "std"),
    number_seeds=("recovery_rate", "size"),
    number_eligible=("number_eligible", "sum")).reset_index()

recovery_table_combined_seed["CI95"] = 3.182 * recovery_table_combined_seed["std_recovery"] / recovery_table_combined_seed["number_seeds"]**0.5

attributes_no_push_mag = ["To", "train_seed", "Ta", "timing"]
recovery_table_combined_push_mag = eligible.groupby(attributes_no_push_mag).agg(
    mean_recovery=("recovered", "mean"),
    number_eligible=("recovered", "size")).reset_index()

attributes_no_push_mag_seed = ["To", "Ta", "timing"]
recovery_table_combined_push_mag_seed = recovery_table_combined_push_mag.groupby(attributes_no_push_mag_seed).agg(
    mean_recovery=("mean_recovery", "mean"),
    std_recovery=("mean_recovery", "std"),
    number_seeds=("mean_recovery", "size"),
    total_eligible=("number_eligible", "sum"),
    min_eligible=("number_eligible", "min")) .reset_index()

recovery_table_combined_push_mag_seed["CI95"] = 3.182 * recovery_table_combined_push_mag_seed["std_recovery"] / recovery_table_combined_push_mag_seed["number_seeds"]**0.5


#pooling results for clean rollouts as a baseline for comparison
clean_table = clean_table.copy()
clean_table["clean_success"] = clean_table["success_step"].notna()

clean_per_seed = clean_table.groupby(["To", "train_seed", "Ta"]).agg(
    success_rate=("clean_success", "mean"),
    score=("max_reward", "mean")).reset_index()

clean_combined = clean_per_seed.groupby(["To", "Ta"]).agg(
    mean_success=("success_rate", "mean"),
    std_success=("success_rate", "std"),
    mean_score=("score", "mean"),
    std_score=("score", "std"),
    number_seeds=("success_rate", "size")).reset_index()

clean_combined["CI95"] = 3.182 * clean_combined["std_success"] / clean_combined["number_seeds"] ** 0.5

# pooling results to calculate score drops
score_drop_no_push_mag = pushed_rows[pushed_rows["clean_passed"]].groupby(attributes_no_push_mag).agg(
    score_drop=("score_drop", "mean"),
    number_pushed=("score_drop", "size")).reset_index()

score_drop_no_push_mag_seed = score_drop_no_push_mag.groupby(attributes_no_push_mag_seed).agg(
    mean_score_drop=("score_drop", "mean"),
    std_score_drop=("score_drop", "std"),
    number_seeds=("score_drop", "size")).reset_index()

score_drop_no_push_mag_seed["CI95"] = 3.182 * score_drop_no_push_mag_seed["std_score_drop"] / score_drop_no_push_mag_seed["number_seeds"] ** 0.5

# Performing Welch test on the score drop associated with 4 seeds of To = 8 vs. 4 seeds of To = 1, 2, 4 separately
# pooled over Ta, timing and magnitude


drop_per_policy = pushed_rows[pushed_rows["clean_passed"]].groupby(["To", "train_seed"]).agg(
    score_drop=("score_drop", "mean")).reset_index()

To8 = drop_per_policy[drop_per_policy["To"] == 8]["score_drop"]
for other_To in [1, 2, 4]:
    b = drop_per_policy[drop_per_policy["To"] == other_To]["score_drop"]
    t, p = stats.ttest_ind(To8, b, equal_var=False)
    print(f"To=8 vs To={other_To}: diff = {To8.mean() - b.mean():.3f}, t = {t:.3f}, p = {p:.3f}")

# Testing score drop as a fucntion of push timing (before vs after). Ta = 1 is excluded
timing_rows = pushed_rows[(pushed_rows["clean_passed"]) & (pushed_rows["Ta"] != 1)]
timing_cost = timing_rows.groupby(["To", "train_seed", "timing"]).agg(
    score_drop=("score_drop", "mean")).reset_index()
timing_together = timing_cost.pivot_table(index=["To", "train_seed"], columns="timing",
                                      values="score_drop").reset_index()

for To in [1, 2, 4, 8]:
    temp = timing_together[timing_together["To"] == To]
    t, p = stats.ttest_rel(temp["before"], temp["after"])
    print(f"To={To}: before - after = {(temp['before'] - temp['after']).mean():.3f}, t = {t:.3f}, p = {p:.3f}")

# computing score drop for each (To,Ta) combination
attributes_no_push_mag_timing = ["To", "train_seed", "Ta"]
score_drop_no_push_mag_timing = pushed_rows[pushed_rows["clean_passed"]].groupby(attributes_no_push_mag_timing).agg(
    score_drop=("score_drop", "mean"),
    number_pushed=("score_drop", "size")).reset_index()

attributes_no_push_mag_timing_seed = ["To", "Ta"]
score_drop_no_push_mag_timing_seed = score_drop_no_push_mag_timing.groupby(attributes_no_push_mag_timing_seed).agg(
    mean_score_drop=("score_drop", "mean"),
    std_score_drop=("score_drop", "std"),
    number_seeds=("score_drop", "size")).reset_index()

score_drop_no_push_mag_timing_seed["CI95"] = 3.182 * score_drop_no_push_mag_timing_seed["std_score_drop"] / score_drop_no_push_mag_timing_seed["number_seeds"] ** 0.5
print(score_drop_no_push_mag_timing_seed)

# figures 
colors  = {1: "#257de0", 2: "#f47230", 4: "#00b894", 8: "#f2a600"}
markers = {1: "o", 2: "s", 4: "^", 8: "D"}
offset  = {1: -0.09, 2: -0.03, 4: 0.03, 8: 0.09}
Ta_values = [1, 2, 4, 8]

# (table, column to plot, panel title)
panels = [
    (clean_combined, "mean_success", "(a) Clean success rate"),
    (score_drop_no_push_mag_timing_seed, "mean_score_drop", "(b) Score drop after push\n(clean-success starts)"),
]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, (table, column, title) in zip(axes, panels):
    for To in [1, 2, 4, 8]:
        rows = table[table["To"] == To].sort_values("Ta")
        x = np.log2(rows["Ta"]) + offset[To]          # Ta = 1, 2, 4, 8 -> evenly spaced 0, 1, 2, 3
        ax.errorbar(x, rows[column], yerr=rows["CI95"],
                    color=colors[To], marker=markers[To], markersize=6,
                    linewidth=2, capsize=3, label=f"$T_o$ = {To}")
    ax.set_xticks(np.log2(Ta_values))
    ax.set_xticklabels(Ta_values)
    ax.set_xlabel("Action horizon $T_a$")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", color="0.9")
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Success rate")
axes[1].set_ylabel("Post-push score drop")
axes[1].axhline(0, color="0.6", linewidth=1)          # zero line = push had no cost
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=[0, 0, 1, 0.92]) 
fig.savefig("results/fig_comparison.pdf")             # for LaTeX
fig.savefig("results/fig_comparison.png", dpi=200)    # for a quick look
print("saved results/fig_comparison.pdf and .png")

# ---------------- LaTeX tables -> results/tables.tex ----------------
tex = []

# ---- Table 1: recovery rate per To x Ta x timing (pooled over push size), mean +- CI95 over 4 seeds ----
rec = recovery_table_combined_push_mag_seed
columns = [(1, "after"), (2, "after"), (2, "before"), (4, "after"), (4, "before"), (8, "after"), (8, "before")]
tex += [r"\begin{table}[t]", r"\centering",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}", r"\toprule",
        r" & $T_a{=}1$ & \multicolumn{2}{c}{$T_a{=}2$} & \multicolumn{2}{c}{$T_a{=}4$} & \multicolumn{2}{c}{$T_a{=}8$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r" & & after & before & after & before & after & before \\", r"\midrule"]
for To in [1, 2, 4, 8]:
    cells = []
    for Ta, timing in columns:
        r = rec[(rec["To"] == To) & (rec["Ta"] == Ta) & (rec["timing"] == timing)].iloc[0]
        cells.append(f"{r['mean_recovery']:.2f} $\\pm$ {r['CI95']:.2f}")
    tex.append(f"$T_o{{=}}{To}$ & " + " & ".join(cells) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}}",
        rf"\caption{{Recovery rate (share of eligible starts that still succeed after the push), pooled over push sizes; mean $\pm$ 95\% CI over 4 training seeds. Eligible: clean rollout succeeds and the pair is identical before the push; at least {int(rec['min_eligible'].min())} eligible starts per seed in every cell.}}",
        r"\label{tab:recovery}", r"\end{table}", ""]

# ---- Table 2: effect of push size, all policies pooled ----
succ  = pushed_rows[pushed_rows["clean_passed"]]
fail  = pushed_rows[~pushed_rows["clean_passed"]]
free  = pushed_rows.groupby("push_mag").apply(lambda x: (x["coverage_after"] > x["coverage_before"]).mean())
delay = recovered_rows.groupby("push_mag")["added_latency"]
q25, med, q75 = delay.quantile(0.25), delay.median(), delay.quantile(0.75)
n_pairs = pushed_rows.groupby("push_mag").size()

mags = [15, 30, 60]
def row(name, values):
        return name + " & " + " & ".join(v.replace("-", "$-$") for v in values) + r" \\"
pct = lambda v: f"{100 * v:.0f}\\%"

tex += [r"\begin{table}[t]", r"\centering\small",
        r"\begin{tabular}{lccc}", r"\toprule",
        r" & 15 px & 30 px & 60 px \\", r"\midrule",
        row("Pushed pairs", [f"{n_pairs[m]}" for m in mags]),
        row("Score drop, clean succeeded", [f"{succ.groupby('push_mag')['score_drop'].mean()[m]:+.3f}" for m in mags]),
        row("Score drop, clean failed",    [f"{fail.groupby('push_mag')['score_drop'].mean()[m]:+.3f}" for m in mags]),
        row("Success after push, clean succeeded (recovery)", [pct(succ.groupby('push_mag')['recovered'].mean()[m]) for m in mags]),
        row("Success after push, clean failed",               [pct(fail.groupby('push_mag')['recovered'].mean()[m]) for m in mags]),
        row("Push increased coverage (free help)", [pct(free[m]) for m in mags]),
        row("Recovery delay, median [quartiles]", [f"{med[m]:.0f} [{q25[m]:.0f}, {q75[m]:.0f}]" for m in mags]),
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Effect of push size, pooled over all policies, $T_a$, timings and seeds (pairs identical before the push only). Score drop = clean post-push max reward $-$ displaced post-push max reward. Delay in steps relative to the clean rollout (negative = faster).}",
        r"\label{tab:pushsize}", r"\end{table}", ""]

# ---- Table 3: statistical tests on per-policy mean score drop (clean-success starts) ----
tex += [r"\begin{table}[t]", r"\centering\small",
        r"\begin{tabular}{llccc}", r"\toprule",
        r"Test & Comparison & Difference & $t$ & $p$ \\", r"\midrule"]
for other_To in [1, 2, 4]:
    b = drop_per_policy[drop_per_policy["To"] == other_To]["score_drop"]
    t, p = stats.ttest_ind(To8, b, equal_var=False)
    tex.append(rf"Welch & $T_o{{=}}8$ vs.\ $T_o{{=}}{other_To}$ & {To8.mean() - b.mean():+.3f} & {t:.2f} & {p:.2f} \\")
tex.append(r"\midrule")
for To in [1, 2, 4, 8]:
    temp = timing_together[timing_together["To"] == To]
    t, p = stats.ttest_rel(temp["before"], temp["after"])
    tex.append(rf"Paired & before $-$ after, $T_o{{=}}{To}$ & {(temp['before'] - temp['after']).mean():+.3f} & {t:.2f} & {p:.2f} \\")
tex += [r"\bottomrule", r"\end{tabular}",
        r"\caption{Tests on per-policy mean score drop (clean-success starts; 4 policies per $T_o$). Welch: pooled over $T_a$, timing and push size. Paired: push right before vs.\ right after a replan, $T_a \in \{2,4,8\}$. Bonferroni thresholds: $0.05/3 \approx 0.017$ (Welch), $0.05/4 = 0.0125$ (paired). No test is significant.}",
        r"\label{tab:tests}", r"\end{table}"]


clean_combined["CI95_score"] = 3.182 * clean_combined["std_score"] / clean_combined["number_seeds"] ** 0.5

lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Clean performance per $T_o$ and $T_a$ (no push), mean $\pm$ 95\% CI over four training seeds.}",
         r"\label{tab:clean}",
         r"\resizebox{\linewidth}{!}{%",
         r"\begin{tabular}{lcccccccc}", r"\toprule",
         r" & \multicolumn{4}{c}{Success rate} & \multicolumn{4}{c}{Score} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r" & $T_a{=}1$ & $T_a{=}2$ & $T_a{=}4$ & $T_a{=}8$ & $T_a{=}1$ & $T_a{=}2$ & $T_a{=}4$ & $T_a{=}8$ \\",
         r"\midrule"]
for To in [1, 2, 4, 8]:
    rows = clean_combined[clean_combined["To"] == To].sort_values("Ta")
    succ = [f"{m:.2f} $\\pm$ {c:.2f}" for m, c in zip(rows["mean_success"], rows["CI95"])]
    score = [f"{m:.2f} $\\pm$ {c:.2f}" for m, c in zip(rows["mean_score"], rows["CI95_score"])]
    lines.append(f"$T_o{{=}}{To}$ & " + " & ".join(succ + score) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
print("\n".join(lines))

with open("results/table_clean.tex", "w") as f:
    f.write("\n".join(lines))
