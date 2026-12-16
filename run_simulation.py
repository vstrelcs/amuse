import numpy as np
import os
import traceback
import warnings
import time
import pandas as pd

from amuse.lab import *
from amuse.units import units
from amuse.community.hermite.interface import Hermite
from amuse.community.hermite_grx.interface import Hermitegrx as HermiteGRX   # the class is called Hermitegrx

from physics import to_float, get_inclinations, critical_velocity, initial_conditions_blackhole_star_system, run_simulation
from initial_conditions import initial_conditions
warnings.filterwarnings("ignore", message="new_binary_from_orbital_elements is deprecated")
os.environ["OMPI_MCA_btl_tcp_if_include"] = "127.0.0.1/8"
os.environ["OMPI_MCA_oob_tcp_if_include"] = "127.0.0.1/8"


# retrieving initial conditions and grids from initial_conditions.py and setting up the run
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

for r_cfg in runs: # loop over each run configuration to compute derived quantities and print summary
    a_in = r_cfg["a_star_au"] | units.AU
    v_c = critical_velocity(mass_bh1, mass_star, mass_bh2, a_in)
    r_cfg["v_inf_kms"] = r_cfg["v_over_vc"] * v_c.value_in(units.kms) # compute the incoming velocity at infinity in km/s
    r_cfg["init_separation_au"] = inner_separation_au * r_cfg["a_star_au"] # compute the initial separation in AU
    print(f'{r_cfg["name"]:24s} v_c = {v_c.value_in(units.kms):5.2f} km/s -> v_inf = {r_cfg["v_inf_kms"]:5.2f} km/s, init_separation = {r_cfg["init_separation_au"]:.0f} AU, b = {r_cfg["b_au"]}')

#n_trials per initial condition: star phase, outer-orbit inclination and approach direction
star_trial_phases_deg = np.linspace(0.0, 360.0, n_trials, endpoint=False) | units.deg # generate evenly spaced trial phases for the inner star in degrees
solvers = [("Hermite", Hermite), ("HermiteGRX", HermiteGRX)]
min_bound_steps = 5 # minimum number of consecutive steps for which the outer body must be bound to consider it a capture


#running the simulation
results_csv = "output/encounter_results.csv"
partial_results_csv = "output/partial_encounter_results.csv"
total_planned = len(runs) * len(runs[0]["b_au"]) * n_trials * len(solvers)

if not os.path.exists(results_csv) and os.path.exists(partial_results_csv):
    pd.read_csv(partial_results_csv).to_csv(results_csv, index=False) #in case of a stopped run

done_keys = set()
if os.path.exists(results_csv):
    df_existing = pd.read_csv(results_csv)
    done_keys = set(
        zip(
            df_existing["run"],
            df_existing["solver"],
            df_existing["int_idx"].astype(int),
            df_existing["trial_idx"].astype(int),
        )
    )
    print(f"Resuming from {results_csv}: {len(done_keys)}/{total_planned} simulations already saved.", flush=True)

try:
    for run_idx, r_cfg in enumerate(runs): #loops over each run configuration in the dictionary
        v_inf = r_cfg["v_inf_kms"] | (units.km / units.s)
        init_separation_au = r_cfg["init_separation_au"]
        axis_with_unit = r_cfg["a_star_au"] | units.AU

        for int_idx, b_au in enumerate(r_cfg["b_au"]): # loops over each initial condition for the incoming black hole
            b_out = b_au | units.AU # convert the impact parameter to units of AU
            # same random inclinations / directions for a given (run, ic) in every rerun of the notebook
            trial_inclinations = get_inclinations(mode="isotropic_random", n_inc=n_trials, max_deg=180.0, seed=1000 * run_idx + int_idx) # generate random trial inclinations for the outer orbit
            trial_rng = np.random.default_rng(1000 * run_idx + int_idx) # create a random number generator with a fixed seed for reproducibility
            trial_approach = trial_rng.uniform(0.0, 360.0, n_trials) | units.deg # generate random approach angles for the outer orbit trials

            for trial_idx, phase_star in enumerate(star_trial_phases_deg): #loops over each trial for the inner star
                inc_out = trial_inclinations[trial_idx]
                star_both_blackholes = initial_conditions_blackhole_star_system( # generate the initial conditions for the black hole binary and inner star system
                    eccentricity_out=1.0,
                    eccentricity_star=0.0,
                    semimajor_axis_star=axis_with_unit,
                    inclination_out=inc_out,
                    true_anomaly_star=phase_star,
                    b_out=b_out,
                    v_inf=v_inf,
                    init_separation=(init_separation_au | units.AU),
                    approach_angle=trial_approach[trial_idx],
                )

                for solver_name, solver_class in solvers: #loops over each solver to run the simulation with the current initial conditions, give dictionary of outputs
                    key = (r_cfg["name"], solver_name, int_idx, trial_idx)
                    if key in done_keys:
                        continue
                    t0 = time.monotonic()
                    row = run_simulation(
                        solver_class=solver_class,
                        solver_name=solver_name,
                        run_name=r_cfg["name"],
                        int_idx=int_idx,
                        trial_idx=trial_idx,
                        star_both_blackholes=star_both_blackholes,
                        axis_with_unit=axis_with_unit,
                        inc_out=inc_out,
                        phase_out=phase_star,
                        v_inf=v_inf,
                        b_out=b_out,
                        init_separation_au=init_separation_au,
                        min_bound_steps=min_bound_steps,
                        max_runtime=MAX_RUNTIME
                    )
                    dt = time.monotonic() - t0
                    GM = constants.G * total_mass_3
                    x = to_float(b_out * v_inf**2 / GM)
                    r_peri = (b_out * v_inf)**2 / GM / (1 + np.sqrt(1 + x**2))
                    row["rp_over_ain"] = to_float(r_peri / axis_with_unit)

                    write_header = not os.path.exists(results_csv)
                    pd.DataFrame([row]).to_csv(results_csv, mode="a", header=write_header, index=False)
                    done_keys.add(key)

                    print(
                        f'[{len(done_keys)}/{total_planned}] {r_cfg["name"]} | '
                        f'b={b_au} | trial={trial_idx} | {solver_name} -> '
                        f'{row["outcome"]} ({dt:.1f}s)',
                        flush=True,
                    )

        print(f'finished {r_cfg["name"]}', flush=True)
except Exception:
    traceback.print_exc()
    raise