def initial_conditions():
    """
    this function is used to define the initial conditions and parameter space that the user
    wishes the simulation to sample.
    mBH1, mBH2 and mstar: masses of the inner BM, incoming BM and inner star in solar masses
    maxruntime: maximum allowed runtime for the simulation in seconds
    innersep: inner binary system seperation in AU (the eccentricity is hard-coded as circular)
    b_arr: array of the impact parameters the user wants to explore, in units of b/innersep
    v_over_vc_arr: array of v_inf values of BH2 the user wants to explore, in units of v/vc, where vc is defined by the critical_velocity physics function
    ntrials: amount of different phase-inclination values sampled over for one v_inf & b pair
    """
    mBH1 = 10, 
    mBH2 = 10, 
    mstar = 0.8, 
    maxruntime = 200, 
    innersep = 5.0, 
    b_arr = [0.25, 0.5, 1.0, 2.0], 
    v_over_vc_arr = [0.5, 0.9, 1.5, 2.0], 
    ntrials = 8

    return mBH1, mBH2, mstar, maxruntime, innersep, b_arr, v_over_vc_arr, ntrials