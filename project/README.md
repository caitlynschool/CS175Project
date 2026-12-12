## File Overview
* train_ppo_shared.py - The parameter sharing PPO agent trains on the double intersection network with an option for delay based or fairness rewards
* train_ppo_single.py - This PPO agent trains on the single intersection network with an option for delay based or fairness rewards
* train_ppo_ind_double.py - The independent PPO agent trains on the double intersection network with an option for delay based or fairness reward
* smoke_test.py - Initial test of the Sumo RL library using a single intersection network and MLP Policy
* plot_curves.py - Generates PPO training reward curves with MatPlotLib across five lambda values for minor road fairness
* plot_curves_double.py - Generates PPO training reward curves for the double intersection network with MatPlotLib, averaging rewards across both traffic lights
* make_routes.py - Outputs the route files in .rou.xml format for a single intersection network using the SUMO default network files 
* make_routes_double.py - Outputs the route files in .rou.xml format for a double intersection network using the SUMO default network files 
* evaluate.py - Evaluates a trained PPO model or the fixed-timer baseline and generates performance metrics across seeds
* common.py - Shared settings for SUMO simulation configuration settings, environment creation, episode evaluation, and custom reward functions
* analyze.py - Compares fixed timer and PPO models in single intersection from generated tripinfo files and generates performance summary tables and graphs.
* analyze_sweep.py - Compares fixed timer and PPO models to generate a trade off curve across the various lambda values of fairness reward
* analyze_double.py - Compares fixed timer and PPO models in double intersection from generated tripinfo files and generates performance summary tables and graphs.
