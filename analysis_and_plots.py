import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from amuse.units import units
from amuse.community.hermite.interface import Hermite
from amuse.community.hermite_grx.interface import Hermitegrx as HermiteGRX   # the class is called Hermitegrx

from physics import get_inclinations, critical_velocity, initial_conditions_blackhole_star_system, run_simulation
from initial_conditions import initial_conditions

# retrieving initial conditions and grids from initial_conditions.py
# this step is required since the visualization of results is based on the specific run params
initial_vals = initial_conditions()

mass_bh1 = initial_vals[0][0] | units.MSun
mass_bh2 = initial_vals[1][0] | units.MSun
mass_star = initial_vals[2][0] | units.MSun
total_mass_3 = mass_bh1 + mass_star + mass_bh2

MAX_RUNTIME = initial_vals[3][0]
n_trials = initial_vals[7]

inner_separation_au = initial_vals[4][0]
b_list = initial_vals[5][0]
b_arr = np.asarray(b_list)
bh2_init_b_arr = inner_separation_au * b_arr
bh2_init_b = list(bh2_init_b_arr)
v_over_vc_arr = initial_vals[6][0]

runs = []
for i, v in enumerate(v_over_vc_arr):
    runs.append({"name": f"v={v}vc", "a_star_au": inner_separation_au, "v_over_vc": v, "b_au": bh2_init_b})

for r_cfg in runs: # loop over each run configuration to compute derived quantities
    a_in = r_cfg["a_star_au"] | units.AU
    v_c = critical_velocity(mass_bh1, mass_star, mass_bh2, a_in)
    r_cfg["v_inf_kms"] = r_cfg["v_over_vc"] * v_c.value_in(units.kms) # compute the incoming velocity at infinity in km/s
    r_cfg["init_separation_au"] = inner_separation_au * r_cfg["a_star_au"] # compute the initial separation in AU
    
star_trial_phases_deg = np.linspace(0.0, 360.0, n_trials, endpoint=False) | units.deg # generate evenly spaced trial phases for the inner star in degrees
solvers = [("Hermite", Hermite), ("HermiteGRX", HermiteGRX)]



# print an overview of all runs
df_encounters = pd.read_csv("output/encounter_results.csv")
df_valid = df_encounters[df_encounters["outcome"] != "timeout"].copy()

# Compute the average outcomes by run and solver for the same parameter set (averaged over the trials)
avg_same_params = (
    df_valid.groupby(["run", "solver", "int_idx", "rp_over_ain"], as_index=False).agg(
        n_repeats=("outcome", "count"), # number of repeats for the same parameter set
        b_AU=("b_AU", "mean"), # impact parameter of this initial condition
        avg_capture=("is_capture", "mean"), # average capture fraction
        avg_flyby=("is_flyby", "mean"), # average flyby fraction
        avg_ejection=("is_ejection", "mean"), # average ejection fraction
        frac_temp_captured=("captured", "mean"), # fraction where BH2 was bound for a while
        avg_final_a_inner_AU=("final_a_inner_AU", "mean"), # average final inner semi-major axis in AU
        avg_final_e_inner=("final_e_inner", "mean"), # average final inner eccentricity
        avg_abs_dE=("final_dE", lambda s: float(np.mean(np.abs(s)))), # average absolute relative change in total energy
    )
)
# binomial error on each averaged fraction
for col in ["avg_capture", "avg_flyby", "avg_ejection"]:
    avg_same_params[col + "_err"] = np.sqrt(avg_same_params[col] * (1 - avg_same_params[col]) / avg_same_params["n_repeats"]) 
avg_same_params.to_csv("output/encounter_averages.csv", index=False)

# Compute the average outcomes by run and solver across all initial conditions of the run
avg_by_run_solver = (
    df_valid.groupby(["run", "solver"], as_index=False).agg(
        n_trials=("outcome", "count"), # number of encounters for the current run and solver
        avg_capture=("is_capture", "mean"), # average capture fraction
        avg_flyby=("is_flyby", "mean"), # average flyby fraction
        avg_ejection=("is_ejection", "mean"), # average ejection fraction
        avg_final_a_inner_AU=("final_a_inner_AU", "mean"), # average final inner semi-major axis in AU
        avg_final_e_inner=("final_e_inner", "mean"), # average final inner eccentricity
        avg_abs_dE=("final_dE", lambda s: float(np.mean(np.abs(s)))), # average absolute relative change in total energy
    )
)

print("=== AVERAGED CAPTURE / FLYBY / EJECTION BY RUN, SOLVER & BH2 INITIAL CONDITION ===")
print(avg_same_params[["run", "solver", "rp_over_ain", "b_AU", "n_repeats", "avg_capture", "avg_flyby",
                       "avg_ejection", "frac_temp_captured", "avg_abs_dE"]].round(3).to_string(index=False))

print("\n=== AVERAGED BY RUN & SOLVER (all initial conditions) ===")
print(avg_by_run_solver.round(3).to_string(index=False))

print("\n=== ALL OUTCOMES (counts) ===")
print(pd.crosstab([df_encounters.run, df_encounters.solver], df_encounters.outcome))


# print comparison of Hermite vs HermiteGRX on identical initial particles. Fraction of trials with the same outcome is computed.
paired = df_valid.pivot_table(index=["run", "int_idx", "trial_idx"], columns="solver", values="outcome", aggfunc="first") # create a pivot table to compare outcomes between solvers for identical initial conditions
paired["same_outcome"] = paired["Hermite"] == paired["HermiteGRX"] # boolean column indicating if both solvers produced the same outcome for each trial

print("fraction of trials where both codes give the same outcome:")
print(paired.groupby("run").same_outcome.mean().round(3))
print("\ntrials where they differ:")
print(paired[~paired.same_outcome])
print("\n|dE/E| (Newtonian energy; for GRX it is not conserved because the PN terms do work):")
print(df_encounters.assign(abs_dE=df_encounters.final_dE.abs()).groupby("solver").abs_dE.describe()[["50%", "max"]])
print("\ncaptures (BH2 orbit around the BH1+star pair, NaN if the bound pair is BH1+BH2 instead):")
print(df_encounters[df_encounters.outcome == "capture"][["run", "solver", "rp_over_ain", "trial_idx",
      "a_out_capture_AU", "ecc_out_capture", "t_final_yr"]].to_string(index=False))



# Plot outcome fractions for different BH2 pericentre distances/proportion of the runs that result in each outcome
outcome_color = {"avg_capture": "#2a78d6", "avg_ejection": "#eb6834", "avg_flyby": "#1baf7a"}
solver_style = {"Hermite": dict(ls="-", marker="o", filled=True), "HermiteGRX": dict(ls="--", marker="s", filled=False)}

run_names = [r["name"] for r in runs]
fig, axes = plt.subplots(1, len(run_names), figsize=(4.2 * len(run_names), 3.8), sharey=True)
for ax, name in zip(axes, run_names):
    for col, color in outcome_color.items():
        for solver_name, _ in solvers:
            s = avg_same_params[(avg_same_params.run == name) & (avg_same_params.solver == solver_name)]
            st = solver_style[solver_name]
            s = s.sort_values("b_AU")
            a_in = next(r["a_star_au"] for r in runs if r["name"] == name)
            x = s["b_AU"] / a_in
            ax.errorbar(x, s[col], yerr=s[col + "_err"], color=color, ls=st["ls"], marker=st["marker"],
                        ms=6, lw=2, elinewidth=1, capsize=0, mec=color, mfc=color if st["filled"] else "white",
                        label=f'{col.replace("avg_", "")} ({solver_name})') #
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(b_list, b_list) # set the x-axis ticks to the impact parameter values for the current run
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("$b / a_{in}$")
    ax.grid(alpha=0.25, lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

axes[0].set_ylabel(f"fraction of {n_trials} trials", fontsize=15)
axes[0].set_ylim(-0.03, 1.03)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.015))

fig.tight_layout(rect=[0, 0.12, 1, 1])
fig.savefig("output/encounter_fractions.pdf", dpi=300, bbox_inches="tight")



# Plot capture probability as a function of velocity, comparing the two solvers
b_color = {0.25: "#2a78d6", 0.5: "#eb6834", 1.0: "#1baf7a", 2.0: "#9467bd"}

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

for ax, solver_name in zip(axes, ["Hermite", "HermiteGRX"]):
    for b_ratio, color in b_color.items():
        x_values = []
        y_values = []
        y_errors = []

        for r in runs:
            name = r["name"]
            v_ratio = float(name.split("v=")[1].split("vc")[0])

            s = avg_same_params[(avg_same_params.run == name) & (avg_same_params.solver == solver_name)].copy()
            a_in = r["a_star_au"]
            s["b_ratio"] = s["b_AU"] / a_in
            s = s[np.isclose(s["b_ratio"], b_ratio)]

            if len(s) == 0:
                continue

            x_values.append(v_ratio)
            y_values.append(s["avg_capture"].iloc[0])
            y_errors.append(s["avg_capture_err"].iloc[0])

        if len(x_values) > 0:
            order = np.argsort(x_values)
            x_values = np.array(x_values)[order]
            y_values = np.array(y_values)[order]
            y_errors = np.array(y_errors)[order]

            ax.errorbar(x_values, y_values, yerr=y_errors, color=color, ls="-", marker="o",
                        ms=9, lw=2.5, elinewidth=1.8, capsize=0, mec=color,
                        label=f"$b/a_{{in}}={b_ratio:g}$")

    ax.set_title(solver_name, fontsize=16)
    ax.set_xlabel("$v_\\infty / v_c$", fontsize=15)
    ax.tick_params(axis="both", labelsize=13)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

axes[0].set_ylabel(f"capture probability (fraction of {n_trials} trials)", fontsize=14)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.05))

fig.tight_layout(rect=[0, 0.12, 1, 1])
fig.savefig("output/capture_probability_vs_velocity.pdf", dpi=300, bbox_inches="tight")



#plotting pdf and gif for hermite
body_color = {"Black Hole 1": "#2a78d6", "Star": "#eb6834", "Black Hole 2": "#1baf7a"}
desired_outcomes = ["capture", "flyby", "ejection"]
desired_run = [f'v={v_over_vc_arr[0]}vc', f'v={v_over_vc_arr[-1]}vc', f'v={v_over_vc_arr[2]}vc']
max_attempts = 300

#for gif
n_frames = 250
fps = 50

length_of_run = (450, 15, 15)
all_trajectories = {}
all_metadata = {}
for i, outcome in enumerate(desired_outcomes):
    hit = df_encounters[(df_encounters.solver == "Hermite") & (df_encounters.outcome == outcome) & (df_encounters.run == desired_run[i])]
    if len(hit) == 0:
        print(f"No original {outcome} example found in df_encounters.")
        continue

    row = hit.iloc[0]
    r_cfg = next(r for r in runs if r["name"] == row["run"])
    run_idx = runs.index(r_cfg)
    int_idx = int(row["int_idx"])
    trial_idx = int(row["trial_idx"])
    a_in = r_cfg["a_star_au"] | units.AU

    trial_inclinations = get_inclinations(mode="isotropic_random", n_inc=n_trials, max_deg=180.0, seed=1000 * run_idx + int_idx)
    trial_approach = (np.random.default_rng(50000 + 1000 * run_idx + int_idx).uniform(0.0, 360.0, n_trials) | units.deg)

    #additional candidate inclinations and approach angles
    retry_seed = 100000 + 10000 * run_idx + 100 * int_idx + trial_idx
    retry_inclinations = get_inclinations(mode="isotropic_random", n_inc=max_attempts - 1, max_deg=180.0, seed=retry_seed)
    retry_approach = (np.random.default_rng(retry_seed + 1).uniform(0.0, 360.0, max_attempts - 1) | units.deg)

    fixed_phase = star_trial_phases_deg[trial_idx]
    result_dict = None
    trajectory = None
    for attempt in range(max_attempts):
        if attempt == 0:
            inclination = trial_inclinations[trial_idx]
            approach_angle = trial_approach[trial_idx]
        else:
            inclination = retry_inclinations[attempt - 1]
            approach_angle = retry_approach[attempt - 1]

        p0 = initial_conditions_blackhole_star_system(
            eccentricity_out=1.0,
            semimajor_axis_star=a_in,
            inclination_out=inclination,
            true_anomaly_star=fixed_phase,
            b_out=row["b_AU"] | units.AU,
            v_inf=row["v_inf_kms"] | units.kms,
            init_separation=r_cfg["init_separation_au"] | units.AU,
            approach_angle=approach_angle)

        result_dict, trajectory, trajectory_times = run_simulation(
            Hermite, "Hermite", row["run"], int_idx, trial_idx, p0, a_in,
            inclination, fixed_phase, row["v_inf_kms"] | units.kms,
            row["b_AU"] | units.AU, r_cfg["init_separation_au"], 
            max_runtime=MAX_RUNTIME, record_trajectory=True, dt_param=0.0001, n_inner_orbits_after=length_of_run[i])

        if result_dict["outcome"] == outcome:
            break
    else:
        continue

    # save the successful trajectory and its metadata
    all_trajectories[outcome] = np.asarray(trajectory)
    all_metadata[outcome] = {
        "run": row["run"],
        "b_AU": row["b_AU"],
        "v_inf_kms": row["v_inf_kms"],
        "a_star_au": r_cfg["a_star_au"],
        "inclination": inclination,
        "approach_angle": approach_angle,
        "phase": fixed_phase,
        "attempt": attempt + 1,
        "final_yr": trajectory_times[-1],
        "times_yr": np.asarray(trajectory_times)}

if not all_trajectories:
    raise RuntimeError("no successful trajectories were generated")
available_outcomes = [outcome for outcome in desired_outcomes if outcome in all_trajectories]

#making the pdf
fig, axes = plt.subplots(1, len(available_outcomes), figsize=(4.5 * len(available_outcomes), 4.5))
axes = np.atleast_1d(axes)

limits = (45, 35, 30)

for ax, outcome, limit in zip(axes, available_outcomes, limits):
    trajectory = all_trajectories[outcome]
    metadata = all_metadata[outcome]

    for k, name in enumerate(body_color):
        ax.plot(trajectory[:, k, 0], trajectory[:, k, 1], lw=1.2, color=body_color[name], label=name)
        ax.plot(trajectory[-1, k, 0], trajectory[-1, k, 1], "o", ms=7, color=body_color[name], mec="white", mew=1.5)
    
    #display final simulation time
    final_time = metadata["times_yr"][-1]
    ax.text(0.03, 0.97, f"$t$ = {final_time:g} yr",
            transform=ax.transAxes, ha="left", va="top", fontsize=12)
    
    lim = limit * metadata["a_star_au"]
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"{outcome}: {metadata['run']}\n" f"$b$={metadata['b_AU']:g} au, " f"$a_{{in}}$={metadata['a_star_au']:g} au", fontsize=12)
    ax.set_xlabel("x [AU]")
    ax.set_ylabel("y [AU]")

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
if handles:
    fig.legend(handles, labels, frameon=False, fontsize=13, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.09))

fig.tight_layout()
fig.savefig("output/encounter_examples_hermite.pdf", dpi=150, bbox_inches="tight")


#making the gif
fig_anim, axes_anim = plt.subplots(1, len(available_outcomes), figsize=(4.5 * len(available_outcomes), 4.8))
axes_anim = np.atleast_1d(axes_anim)
all_lines = {}
all_markers = {}

#time counter
time_text = fig_anim.text(0.5, 0.91, "", ha="center", va="center", fontsize=10)

for ax, outcome, limit in zip(axes_anim, available_outcomes, limits):
    trajectory = all_trajectories[outcome]
    metadata = all_metadata[outcome]

    all_lines[outcome] = []
    all_markers[outcome] = []

    for k, name in enumerate(body_color):
        line, = ax.plot([], [], lw=1.2, color=body_color[name], label=name)
        marker, = ax.plot([], [], "o", ms=7, color=body_color[name], mec="white", mew=1.5)
        all_lines[outcome].append(line)
        all_markers[outcome].append(marker)

    lim = limit * metadata["a_star_au"]
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"{outcome}: {metadata['run']}\n" f"$b$={metadata['b_AU']:g} au, "
        f"$a_{{in}}$={metadata['a_star_au']:g} au", fontsize=9)
    ax.set_xlabel("x [AU]")
    ax.set_ylabel("y [AU]")

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

# Legend
handles, labels = axes_anim[0].get_legend_handles_labels()
if handles:
    fig_anim.legend(handles, labels, frameon=False, fontsize=10, loc="upper center",
                    ncol=3, bbox_to_anchor=(0.5, 0.99))

# Reserve space for legend, time counter and axis labels
fig_anim.subplots_adjust(top=0.80, bottom=0.19, wspace=0.3)

# Update all three encounters at each animation frame
def update(frame):
    artists = []

    time_labels = []

    for outcome in available_outcomes:
        trajectory = all_trajectories[outcome]
        times = all_metadata[outcome]["times_yr"]

        idx = round(frame / (n_frames - 1) * (len(trajectory) - 1))

        for k in range(3):
            all_lines[outcome][k].set_data(
                trajectory[:idx + 1, k, 0],
                trajectory[:idx + 1, k, 1]
            )
            all_markers[outcome][k].set_data(
                [trajectory[idx, k, 0]],
                [trajectory[idx, k, 1]]
            )
            artists.append(all_lines[outcome][k])
            artists.append(all_markers[outcome][k])

        time_labels.append(f"{outcome}: {times[idx]:.1e} yr")

    time_text.set_text("          |          ".join(time_labels))
    artists.append(time_text)

    return artists

ani = animation.FuncAnimation(fig_anim, update, frames=n_frames, interval=1000 / fps, blit=False)
ani.save("output/encounter_examples_hermite.gif", writer=animation.PillowWriter(fps=fps), dpi=140)
plt.close(fig_anim)



#plotting pdf and gif for hermiteGRX
body_color = {"Black Hole 1": "#2a78d6", "Star": "#eb6834", "Black Hole 2": "#1baf7a"}
desired_outcomes = ["capture", "flyby", "ejection"]
desired_run = [f'v={v_over_vc_arr[0]}vc', f'v={v_over_vc_arr[-1]}vc', f'v={v_over_vc_arr[2]}vc']
max_attempts = 300

#for gif
n_frames = 250
fps = 50

length_of_run = (450, 15, 15)
all_trajectories = {}
all_metadata = {}
for i, outcome in enumerate(desired_outcomes):
    hit = df_encounters[(df_encounters.solver == "HermiteGRX") & (df_encounters.outcome == outcome) & (df_encounters.run == desired_run[i])]
    if len(hit) == 0:
        print(f"No original {outcome} example found in df_encounters.")
        continue

    row = hit.iloc[0]
    r_cfg = next(r for r in runs if r["name"] == row["run"])
    run_idx = runs.index(r_cfg)
    int_idx = int(row["int_idx"])
    trial_idx = int(row["trial_idx"])
    a_in = r_cfg["a_star_au"] | units.AU

    trial_inclinations = get_inclinations(mode="isotropic_random", n_inc=n_trials, max_deg=180.0, seed=1000 * run_idx + int_idx)
    trial_approach = (np.random.default_rng(50000 + 1000 * run_idx + int_idx).uniform(0.0, 360.0, n_trials) | units.deg)

    #additional candidate inclinations and approach angles
    retry_seed = 100000 + 10000 * run_idx + 100 * int_idx + trial_idx
    retry_inclinations = get_inclinations(mode="isotropic_random", n_inc=max_attempts - 1, max_deg=180.0, seed=retry_seed)
    retry_approach = (np.random.default_rng(retry_seed + 1).uniform(0.0, 360.0, max_attempts - 1) | units.deg)

    fixed_phase = star_trial_phases_deg[trial_idx]
    result_dict = None
    trajectory = None
    for attempt in range(max_attempts):
        if attempt == 0:
            inclination = trial_inclinations[trial_idx]
            approach_angle = trial_approach[trial_idx]
        else:
            inclination = retry_inclinations[attempt - 1]
            approach_angle = retry_approach[attempt - 1]

        p0 = initial_conditions_blackhole_star_system(
            eccentricity_out=1.0,
            semimajor_axis_star=a_in,
            inclination_out=inclination,
            true_anomaly_star=fixed_phase,
            b_out=row["b_AU"] | units.AU,
            v_inf=row["v_inf_kms"] | units.kms,
            init_separation=r_cfg["init_separation_au"] | units.AU,
            approach_angle=approach_angle)

        result_dict, trajectory, trajectory_times = run_simulation(
            HermiteGRX, "HermiteGRX", row["run"], int_idx, trial_idx, p0, a_in,
            inclination, fixed_phase, row["v_inf_kms"] | units.kms,
            row["b_AU"] | units.AU, r_cfg["init_separation_au"], 
            max_runtime=MAX_RUNTIME, record_trajectory=True, dt_param=0.0001, n_inner_orbits_after=length_of_run[i])

        if result_dict["outcome"] == outcome:
            break
    else:
        continue

    # save the successful trajectory and its metadata
    all_trajectories[outcome] = np.asarray(trajectory)
    all_metadata[outcome] = {
        "run": row["run"],
        "b_AU": row["b_AU"],
        "v_inf_kms": row["v_inf_kms"],
        "a_star_au": r_cfg["a_star_au"],
        "inclination": inclination,
        "approach_angle": approach_angle,
        "phase": fixed_phase,
        "attempt": attempt + 1,
        "final_yr": trajectory_times[-1],
        "times_yr": np.asarray(trajectory_times)}

if not all_trajectories:
    raise RuntimeError("no successful trajectories were generated")
available_outcomes = [outcome for outcome in desired_outcomes if outcome in all_trajectories]

#making the pdf
fig, axes = plt.subplots(1, len(available_outcomes), figsize=(4.5 * len(available_outcomes), 4.5))
axes = np.atleast_1d(axes)

limits = (45, 35, 30)

for ax, outcome, limit in zip(axes, available_outcomes, limits):
    trajectory = all_trajectories[outcome]
    metadata = all_metadata[outcome]

    for k, name in enumerate(body_color):
        ax.plot(trajectory[:, k, 0], trajectory[:, k, 1], lw=1.2, color=body_color[name], label=name)
        ax.plot(trajectory[-1, k, 0], trajectory[-1, k, 1], "o", ms=7, color=body_color[name], mec="white", mew=1.5)
    
    #display final simulation time
    final_time = metadata["times_yr"][-1]
    ax.text(0.03, 0.97, f"$t$ = {final_time:g} yr",
            transform=ax.transAxes, ha="left", va="top", fontsize=12)
    
    lim = limit * metadata["a_star_au"]
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"{outcome}: {metadata['run']}\n" f"$b$={metadata['b_AU']:g} au, " f"$a_{{in}}$={metadata['a_star_au']:g} au", fontsize=12)
    ax.set_xlabel("x [AU]")
    ax.set_ylabel("y [AU]")

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
if handles:
    fig.legend(handles, labels, frameon=False, fontsize=13, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.09))

fig.tight_layout()
fig.savefig("output/encounter_examples_hermiteGRX.pdf", dpi=150, bbox_inches="tight")


#making the gif
fig_anim, axes_anim = plt.subplots(1, len(available_outcomes), figsize=(4.5 * len(available_outcomes), 4.8))
axes_anim = np.atleast_1d(axes_anim)
all_lines = {}
all_markers = {}

#time counter
time_text = fig_anim.text(0.5, 0.91, "", ha="center", va="center", fontsize=10)

for ax, outcome, limit in zip(axes_anim, available_outcomes, limits):
    trajectory = all_trajectories[outcome]
    metadata = all_metadata[outcome]

    all_lines[outcome] = []
    all_markers[outcome] = []

    for k, name in enumerate(body_color):
        line, = ax.plot([], [], lw=1.2, color=body_color[name], label=name)
        marker, = ax.plot([], [], "o", ms=7, color=body_color[name], mec="white", mew=1.5)
        all_lines[outcome].append(line)
        all_markers[outcome].append(marker)

    lim = limit * metadata["a_star_au"]
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"{outcome}: {metadata['run']}\n" f"$b$={metadata['b_AU']:g} au, "
        f"$a_{{in}}$={metadata['a_star_au']:g} au", fontsize=9)
    ax.set_xlabel("x [AU]")
    ax.set_ylabel("y [AU]")

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

# Legend
handles, labels = axes_anim[0].get_legend_handles_labels()
if handles:
    fig_anim.legend(handles, labels, frameon=False, fontsize=10, loc="upper center",
                    ncol=3, bbox_to_anchor=(0.5, 0.99))

# Reserve space for legend, time counter and axis labels
fig_anim.subplots_adjust(top=0.80, bottom=0.19, wspace=0.3)

# Update all three encounters at each animation frame
def update(frame):
    artists = []

    time_labels = []

    for outcome in available_outcomes:
        trajectory = all_trajectories[outcome]
        times = all_metadata[outcome]["times_yr"]

        idx = round(frame / (n_frames - 1) * (len(trajectory) - 1))

        for k in range(3):
            all_lines[outcome][k].set_data(
                trajectory[:idx + 1, k, 0],
                trajectory[:idx + 1, k, 1]
            )
            all_markers[outcome][k].set_data(
                [trajectory[idx, k, 0]],
                [trajectory[idx, k, 1]]
            )
            artists.append(all_lines[outcome][k])
            artists.append(all_markers[outcome][k])

        time_labels.append(f"{outcome}: {times[idx]:.1e} yr")

    time_text.set_text("          |          ".join(time_labels))
    artists.append(time_text)

    return artists

ani = animation.FuncAnimation(fig_anim, update, frames=n_frames, interval=1000 / fps, blit=False)
ani.save("output/encounter_examples_hermiteGRX.gif", writer=animation.PillowWriter(fps=fps), dpi=140)
plt.close(fig_anim)