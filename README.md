AMUSE Leiden University course, black hole capture by binary system project.
developed by: Emory Murff, Viesturs Streļčs, Justin Kobrin.
AMUSE-2026.3.0 was used.

We provide 4 python scripts, the output used for our project (in directory 'project_outputs'),
and an empty directory 'output' where the output of your run will be saved.


Now, the running sequence (run all files in this sequence):

1. The file initial_conditions.py is where you input the initial conditions and parameters you wish to sweep over.
An example set which should take about 13 minutes in total to run has been provided for testing purposes,
and the parameters we used to develop the project are provided in commented lines.

2. physics.py defines all the physics functions used for this project.

3. run_simulation.py runs the integrator and saves the final parameters of each case in a csv file.
This should take around 7 minutes to run with the given initial conditions.

4. analysis_and_plots.py uses the existing csv file to print interesting statistics in the terminal and save some
averaged statistics to another csv file. It also saves 4 plots as pdf's: an overall statistics plot,
capture statistics and an example trajectory of each of the three outcomes for both Hermite and HermiteGRX.
Alongside those, it saves 2 gif files with the example trajectories animated.
This script takes about 6 minutes to run, since the entire trajectory of a run is not stored during
run_simulation.py, and those cases of interest are run again here to create the plots and animations.