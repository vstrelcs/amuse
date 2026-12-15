import numpy as np
import warnings
import time

from amuse.units import units
from amuse.lab import nbody_system
from amuse.lab import *
from amuse.ext.orbital_elements import new_binary_from_orbital_elements
from amuse.ext.orbital_elements import get_orbital_elements_from_binary
from amuse.ext.orbital_elements import semimajor_axis_to_orbital_period
from amuse.community.hermite.interface import Hermite
from amuse.community.hermite_grx.interface import Hermitegrx as HermiteGRX   # the class is called Hermitegrx
from amuse.datamodel import Particle, Particles
warnings.filterwarnings("ignore", message="new_binary_from_orbital_elements is deprecated")


def to_float(q):
    """AMUSE turns dimensionless quantities into plain floats; handle both."""
    return q.value_in(units.none) if hasattr(q, "value_in") else float(q)


def get_inclinations(mode = "kozai_regimes", n_inc=3, max_deg=90.0, seed=None):
    """
    Generates outer inclination angles from physical criteria.
    The different modes are:
      - 'kozai_regimes': coplanar (0 deg), Kozai critical (~39.23 deg), polar (90 deg)
      - 'kozai_full': full range including retrograde Kozai (~140.77 deg) and retrograde coplanar (180 deg)
      - 'isotropic_grid': deterministic grid uniform in cos(i) from 0 deg to max_deg
      - 'isotropic_random': random sample uniform in cos(i) from 0 deg to max_deg
    """
    kozai_crit_deg = float(np.degrees(np.arccos(np.sqrt(3.0 / 5.0)))) # Kozai critical angle in degrees

    if mode == "kozai_regimes":
        vals = [0.0, kozai_crit_deg, 90.0][:n_inc] #three key prograde regimes—coplanar (0.0°), the Kozai–Lidov threshold (~39.23°), and polar (90.0°). slices [:n_inc] in case you ask for fewer than 3 angles
    elif mode == "kozai_full":
        kozai_retro_deg = 180.0 - kozai_crit_deg
        vals = [0.0, kozai_crit_deg, 90.0, kozai_retro_deg, 180.0][:n_inc] #5-point list spanning prograde coplanar (0°), prograde Kozai critical (~39.23°), polar (90°), retrograde Kozai critical (~140.77°), and retrograde coplanar (180°)
    elif mode == "isotropic_grid":
        cos_start = 1.0 # cos(0°), starting point for isotropic grid
        cos_end = float(np.cos(np.radians(max_deg))) # cos(max_deg), ending point for isotropic grid
        cos_vals = np.linspace(cos_start, cos_end, n_inc) # generate n_inc evenly spaced values in cos(i) for the isotropic grid
        vals = np.degrees(np.arccos(cos_vals)) # convert the isotropic grid cos(i) values to inclination angles in degrees
    elif mode == "isotropic_random":
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()
        cos_start = 1.0 # cos(0°), starting point for isotropic random sampling
        cos_end = float(np.cos(np.radians(max_deg))) # cos(max_deg), ending point for isotropic random sampling
        cos_vals = rng.uniform(cos_end, cos_start, n_inc) # low must be <= high for numpy # generate n_inc random values in cos(i) for the isotropic random sampling
        cos_vals_clipped = np.clip(cos_vals, -1.0, 1.0) # clip the random cos(i) values to the valid range [-1, 1]
        vals = np.degrees(np.arccos(cos_vals_clipped)) # convert the random cos(i) values to inclination angles in degrees
    else:
        raise ValueError("Unknown mode: {}".format(mode))

    return np.asarray(vals, dtype=float) | units.deg


def outer_orbit_energy_and_ecc(particles, G=constants.G):
    """Return (E_out, ecc_out, a_out) for Black Hole 2 relative to the inner binary (0:2)."""
    inner = particles[0:2]
    bh2 = particles[2]
    m_inner = inner.mass.sum()
    m_outer = bh2.mass
    mu = G * (m_inner + m_outer) #standard gravitational parameter for the outer orbit

    #bh2's position and velocity relative to the inner binary's center of mass
    r_vector = bh2.position - inner.center_of_mass() 
    v_vector = bh2.velocity - inner.center_of_mass_velocity()
    r = r_vector.length()
    v2 = v_vector.dot(v_vector)

    #orbital energy
    eps = 0.5 * v2 - mu / r #specific orbital energy of the outer orbit
    e_out_energy = (m_inner * m_outer / (m_inner + m_outer)) * eps #orbital energy of the outer orbit

    #eccentricity of the outer orbit (vector magnitude)
    e_vector = ((v2 - mu / r) * r_vector - r_vector.dot(v_vector) * v_vector) / mu 
    e_ecc_sq = e_vector.dot(e_vector)
    e_ecc_sq_val = float(e_ecc_sq.value_in(units.none) if hasattr(e_ecc_sq, "unit") else e_ecc_sq)
    ecc_out = float(np.sqrt(max(0.0, e_ecc_sq_val)))

    #semi-major axis of the outer orbit (positive when eps < 0)
    a_out = -mu / (2.0 * eps)
    a_out_val = float(a_out.value_in(units.m) if hasattr(a_out, "unit") else a_out)
    
    return e_out_energy, ecc_out, a_out


def critical_velocity(m_bh1, m_star, m_bh2, a_in, G=constants.G):
    """Largest v_inf for which BH2 can end up bound to the BH1+star pair: the pair can absorb at most
    its binding energy G m1 m* / 2a, and BH2 brings in (1/2) mu_out v_inf^2."""
    m_inner = m_bh1 + m_star
    mu_out = m_inner * m_bh2 / (m_inner + m_bh2)
    critical_velocity = (G * m_bh1 * m_star / (a_in * mu_out)).sqrt()
    return critical_velocity


def tidal_radius(r_star, m_star, m_bh):
    """Star is torn apart inside r_t = R* (M_BH / m*)^(1/3)."""
    tidal_radius = r_star * (m_bh / m_star) ** (1.0 / 3.0)
    return tidal_radius


def time_to_pericenter(particles, G=constants.G):
    """Time until BH2 reaches pericentre of its (hyperbolic) orbit around the BH1+star centre of mass."""
    inner = particles[0:2]
    bh2 = particles[2]
    m_tot = inner.mass.sum() + bh2.mass

    r = (bh2.position - inner.center_of_mass()).length()
    v = (bh2.velocity - inner.center_of_mass_velocity()).length()

    eps = 0.5 * v**2 - G * m_tot / r # specific orbital energy of the hyperbolic orbit

    a_hyp = G * m_tot / (2 * eps) # semi-major axis of the hyperbolic orbit
    _, ecc, _ = outer_orbit_energy_and_ecc(particles, G=G)
    cosh_F = (to_float(r / a_hyp) + 1.0) / ecc # hyperbolic eccentric anomaly relation: r = a (e cosh F - 1)
    F = np.arccosh(cosh_F) # hyperbolic eccentric anomaly
    mean_anomaly = ecc * np.sinh(F) - F
    return mean_anomaly / (G * m_tot / a_hyp**3).sqrt()


def initial_conditions_blackhole_star_system(
        eccentricity_out,
        eccentricity_star=0.0,
        semimajor_axis_star=30 | units.AU,
        semimajor_axis_outer=300 | units.AU,
        inclination_out=0.0 | units.deg,
        true_anomaly_out=0.0 | units.deg,
        true_anomaly_star=0.0 | units.deg,
        b_out=None, # impact parameter for the outer hyperbolic encounter
        v_inf=None, # relative velocity at infinity for the outer hyperbolic encounter
        init_separation=None, # initial separation for the outer hyperbolic encounter
        approach_angle=0.0 | units.deg, # rotation of the incoming orbit about z (direction BH2 comes from)
        ):

    """Build 3-body system (BH1, Star, BH2) with inner eccentricity forced to 0.0.
    Supports either hyperbolic (b_out, v_inf, init_separation) or semi-major-axis outer setup.
    For the hyperbolic case BH2 starts at distance init_separation on the INBOUND branch of its orbit
    (true_anomaly_out is then not used: the starting true anomaly follows from init_separation)."""

    eccentricity_star = 0.0 # inner binary eccentricity is forced to 0.0
    mass_blackhole_1 = 10 | units.MSun
    mass_blackhole_2 = 10 | units.MSun
    mass_star = 0.8 | units.MSun

    #ensuring units
    a_in = semimajor_axis_star if hasattr(semimajor_axis_star, "unit") else semimajor_axis_star | units.AU
    phase_star = true_anomaly_star if hasattr(true_anomaly_star, "unit") else true_anomaly_star | units.deg
    phase_out = true_anomaly_out if hasattr(true_anomaly_out, "unit") else true_anomaly_out | units.deg
    inclination = inclination_out if hasattr(inclination_out, "unit") else inclination_out | units.deg
    approach = approach_angle if hasattr(approach_angle, "unit") else approach_angle | units.deg

    star_blackhole_binary = new_binary_from_orbital_elements( #inner binary
        mass1=mass_blackhole_1,
        mass2=mass_star,
        semimajor_axis=a_in,
        eccentricity=eccentricity_star,
        true_anomaly=phase_star,
        G=constants.G
    )
    star_blackhole_binary.name = ['Black Hole 1', 'Star']
    # put the inner binary's centre of mass at the origin before adding the outer orbit
    star_blackhole_binary.position -= star_blackhole_binary.center_of_mass()
    star_blackhole_binary.velocity -= star_blackhole_binary.center_of_mass_velocity()

    inner_binary_mass = mass_blackhole_1 + mass_star
    total_mass = inner_binary_mass + mass_blackhole_2

    # compute the outer orbit parameters based on the provided impact parameter and relative velocity
    if b_out is not None and v_inf is not None: # setup outer hyperbolic encounter if impact parameter and relative velocity are provided
        b_q = b_out if hasattr(b_out, "unit") else b_out | units.AU
        v_q = v_inf if hasattr(v_inf, "unit") else (v_inf | (units.km / units.s))
        r0_q = ( #pericenter distance for the hyperbolic encounter
            (init_separation if hasattr(init_separation, "unit") else init_separation | units.AU)
            if init_separation is not None
            else (500 | units.AU)
        )
        h_spec = b_q * v_q # specific angular momentum of the hyperbolic encounter
        p_out = (h_spec**2) / (constants.G * total_mass) # semi-latus rectum of the hyperbolic orbit
        e_out_calc = float(np.sqrt(1.0 + to_float((b_q * (v_q**2)) / (constants.G * total_mass)) ** 2)) # eccentricity of the hyperbolic orbit
        r_peri = p_out / (1.0 + e_out_calc)

        # true anomaly at which the separation equals init_separation, on the inbound branch (f < 0)
        cos_f = (to_float(p_out / r0_q) - 1.0) / e_out_calc
        if r0_q <= r_peri or abs(cos_f) > 1:
            raise ValueError("init_separation must be larger than the pericentre of the incoming orbit.")
        f_rad = -np.arccos(cos_f)

        r_mag = r0_q.value_in(units.m) # magnitude of the relative position vector
        r_rel = np.array([r_mag * np.cos(f_rad), r_mag * np.sin(f_rad), 0.0]) | units.m # relative position vector in meters
        v_scale = np.sqrt(constants.G * total_mass / p_out) # velocity scale for the hyperbolic orbit
        v_rel = v_scale * np.array([-np.sin(f_rad), e_out_calc + np.cos(f_rad), 0.0]) # relative velocity vector

        # rotate about z (direction BH2 comes from), then about x (inclination of the outer orbit) to allow for various approach angles and inclinations
        psi = approach.value_in(units.rad) # approach angle in radians
        inclination_rad = inclination.value_in(units.rad) # inclination in radians
        cz, sz = np.cos(psi), np.sin(psi)
        c, s = np.cos(inclination_rad), np.sin(inclination_rad)
        for label in ("r", "v"): #loops over the relative position and velocity vectors to apply rotations
            vec = r_rel if label == "r" else v_rel
            xv = vec[0].value_in(vec.unit)
            yv = vec[1].value_in(vec.unit)
            zv = vec[2].value_in(vec.unit)
            xv, yv = cz * xv - sz * yv, sz * xv + cz * yv # rotate about z-axis by the approach angle psi (azimuthal)
            rot = np.array([xv, c * yv - s * zv, s * yv + c * zv]) | vec.unit # rotate about x-axis by the inclination angle
            if label == "r":
                r_rel = rot
            else:
                v_rel = rot

        # shift the inner binary (star and black hole 1) to account for the outer orbit
        star_blackhole_binary.position += -(mass_blackhole_2 / total_mass) * r_rel
        star_blackhole_binary.velocity += -(mass_blackhole_2 / total_mass) * v_rel

        blackhole_2 = Particle()
        blackhole_2.name = "Black Hole 2"
        blackhole_2.mass = mass_blackhole_2
        blackhole_2.position = (inner_binary_mass / total_mass) * r_rel
        blackhole_2.velocity = (inner_binary_mass / total_mass) * v_rel

        star_both_blackholes = star_blackhole_binary.copy()
        star_both_blackholes.add_particle(blackhole_2)

    else: # if the outer binary is specified, set up the outer orbit
        a_out = (semimajor_axis_outer if hasattr(semimajor_axis_outer, "unit") else semimajor_axis_outer | units.AU)

        blackhole_binary = new_binary_from_orbital_elements( #outer binary
            mass1 = inner_binary_mass,
            mass2 = mass_blackhole_2,
            semimajor_axis = a_out,
            eccentricity = eccentricity_out,
            true_anomaly = phase_out,
            inclination = inclination,
            G=constants.G
        )

        blackhole_binary.name = ['Fake Black Hole 1 (do not use)', 'Black Hole 2']

        # Shift the inner binary (star and black hole 1) center of mass to match the position of the fake black hole 1 in the outer binary
        fake_black_hole_1 = blackhole_binary[blackhole_binary.name == 'Fake Black Hole 1 (do not use)'][0]
        com_pos = star_blackhole_binary.center_of_mass()
        com_vel = star_blackhole_binary.center_of_mass_velocity()
        shift_pos = fake_black_hole_1.position - com_pos
        shift_vel = fake_black_hole_1.velocity - com_vel
        star_blackhole_binary.position += shift_pos
        star_blackhole_binary.velocity += shift_vel

        #position black hole 2 relative to the orter binary orbit
        blackhole_2 = blackhole_binary[blackhole_binary.name == 'Black Hole 2'].copy()
        blackhole_2.position = star_blackhole_binary.center_of_mass() + (blackhole_binary[1].position - blackhole_binary[0].position)
        blackhole_2.velocity = star_blackhole_binary.center_of_mass_velocity() + (blackhole_binary[1].velocity - blackhole_binary[0].velocity)
        blackhole_2.name = ['Black Hole 2']

        star_blackhole_binary.add_particles(blackhole_2)
        star_both_blackholes = star_blackhole_binary.copy()

    star_both_blackholes.position -= star_both_blackholes.center_of_mass()
    star_both_blackholes.velocity -= star_both_blackholes.center_of_mass_velocity()
    return star_both_blackholes


def classify_encounter(particles,
    captured,
    final_e_out_energy,
    final_ecc_out,
    G=constants.G,
    inner_unbound = False,
    init_separation_au = None
):
    """Classify encounter into 'capture', 'ejection', or 'flyby'."""

    r_in = (particles[1].position - particles[0].position).length() #dist between inner binary components
    v_in = particles[1].velocity - particles[0].velocity # relative velocity of inner binary components
    eps_in = (0.5 * v_in.dot(v_in) - G * particles[0:2].mass.sum() / r_in).value_in(units.m**2 / units.s**2) # specific orbital energy of inner binary

    if eps_in > 0.0: # if inner binary is unbound
        return "ejection"
    if final_e_out_energy.value_in(units.J) < 0.0 and 0.0 <= final_ecc_out < 1.0: # if outer orbit is bound and elliptical
        return "capture"
    if captured: # if BH2 was bound for a while but has left again
        return "ejection"
    return "flyby"


def build_timeout_row(
    *,
    run_name,
    solver_name,
    int_idx,
    trial_idx,
    b_out,
    v_inf,
    phase_out,
    inc_out,
    axis_with_unit,
    disrupted,
    captured,
    capture_time,
    t_peri,
    t_final,
    min_star_bh_AU,
    inner_unbound,
    min_e_out_J,
    min_ecc_out,
    dE_val,
    final_a_inner_AU,
    final_e_inner,
    timed_out = 1.0,
    dist
):
    return {
        "run": run_name,
        "solver": solver_name,
        "int_idx": int_idx,
        "trial_idx": trial_idx,
        "b_AU": float(b_out.value_in(units.AU)),
        "v_inf_kms": float(v_inf.value_in(units.kms)),
        "phase_star_deg": float(phase_out.value_in(units.deg)),
        "inc_out_deg": float(inc_out.value_in(units.deg)),
        "axis_star_AU": float(axis_with_unit.value_in(units.AU)),
        "outcome": "timeout",
        "disrupted": disrupted,
        "is_capture": 0.0,
        "is_flyby": 0.0,
        "is_ejection": 0.0,
        "captured": captured,
        "capture_time_yr": float(capture_time.value_in(units.yr)) if capture_time is not None else np.nan,
        "t_peri_yr": float(t_peri.value_in(units.yr)),
        "t_final_yr": float(t_final.value_in(units.yr)),
        "min_star_bh_AU": float(min_star_bh_AU),
        "inner_unbound": inner_unbound,
        "min_e_out_J": float(min_e_out_J),
        "min_ecc_out": float(min_ecc_out),
        "a_out_capture_AU": np.nan,
        "ecc_out_capture": np.nan,
        "final_dE": dE_val,
        "final_a_inner_AU": final_a_inner_AU,
        "final_e_inner": final_e_inner,
        "timed_out": 1.0,
        'dist': dist.value_in(units.AU)

    }


def run_simulation(
    solver_class,
    solver_name,
    run_name,
    int_idx,
    trial_idx,
    star_both_blackholes,
    axis_with_unit,
    inc_out,
    phase_out,
    v_inf,
    b_out,
    init_separation_au,
    min_bound_steps=3,
    n_inner_orbits_after=100, # keep integrating for this many inner orbits after BH2's pericentre
    checks_per_orbit=10, # how often (per inner orbit) the state is checked
    dt_param=0.01, # same accuracy setting for both codes
    radius_star=1 | units.RSun,
    record_trajectory=False,
    max_runtime = 600,
):
    """Run a three-body simulation with the given initial conditions."""
    
    t_start = time.monotonic() # record the start time of the simulation
    timed_out = False # flag to indicate if the simulation exceeded the maximum runtime

    particles = star_both_blackholes.copy() # make a local copy of the initial particle configuration so that the original is not modified during the simulation

    # radii for collision detection: the star is "hit" when a black hole gets inside its tidal radius
    r_disrupt = tidal_radius(radius_star, particles[1].mass, particles[0].mass)
    particles[0].radius = 0 | units.RSun
    particles[1].radius = r_disrupt
    particles[2].radius = 0 | units.RSun

    orbit_inner = get_orbital_elements_from_binary(particles[0:2], G=constants.G)
    Porb = semimajor_axis_to_orbital_period(orbit_inner[2], particles[0:2].mass.sum()) # orbital period of the inner binary

    # create a single particle representing the inner binary's center of mass
    combined_inner = Particles(1)
    combined_inner.mass = particles[0:2].mass.sum()
    combined_inner.position = particles[0:2].center_of_mass()
    combined_inner.velocity = particles[0:2].center_of_mass_velocity()

    # create a particle set for the outer system consisting of the inner binary's combined particle and the outer body
    outer_system = Particles()
    outer_system.add_particle(combined_inner[0])
    outer_system.add_particle(particles[2])
    orbit_outer = get_orbital_elements_from_binary(outer_system, G=constants.G)

    a_out_au = orbit_outer[2].value_in(units.AU) # semimajor axis of the outer orbit in AU

    # if the outer orbit's semimajor axis is finite and positive (bound/elliptical), compute its orbital period
    if np.isfinite(a_out_au) and a_out_au > 0.0:
        Porb2 = semimajor_axis_to_orbital_period(orbit_outer[2], particles[0:2].mass.sum() + particles[2].mass)
        end_time = 25 * Porb2.as_quantity_in(units.yr) # set end time based on the outer orbit's period for bound/elliptical orbit
        t_peri = 0 | units.yr
    else: #hyperbolic or unbound outer orbit: time to reach pericentre + n_inner_orbits_after inner orbits
        t_peri = time_to_pericenter(particles).as_quantity_in(units.yr)
        end_time = (t_peri + n_inner_orbits_after * Porb).as_quantity_in(units.yr)

    converter = nbody_system.nbody_to_si(particles.mass.sum(), axis_with_unit)
    gravity = solver_class(converter) # initialize the gravity solver with the unit converter

    try:
        gravity.parameters.dt_param = dt_param # both Hermite codes call their timestep accuracy dt_param
        if solver_name == "HermiteGRX":
            # without these HermiteGRX is just Newtonian Hermite (default perturbation is "None")
            gravity.parameters.integrator = "SymmetrizedHermite"
            gravity.parameters.perturbation = "2.5PN_EIH" # 1PN EIH + 2.5PN gravitational-wave radiation reaction
            gravity.parameters.light_speed = constants.c
        gravity.particles.add_particles(particles) # add the particles to the gravity solver

        # enable collision detection if supported
        collision_detection = gravity.stopping_conditions.collision_detection
        if collision_detection.is_supported():
            collision_detection.enable()

        channel_from_gravity = gravity.particles.new_channel_to(particles) # create a channel to update particle states from the gravity solver
        channel_from_gravity.copy() # copy the initial particle states from the gravity solver

        # compute the initial kinetic, potential, and total energy of the system
        Ek0 = particles.kinetic_energy()
        Ep0 = particles.potential_energy()
        Etot0 = Ek0 + Ep0

        dt = Porb / checks_per_orbit
        bound_steps = 0
        captured = False
        capture_time = None
        disrupted = False
        min_e_out_J = np.inf
        min_ecc_out = np.inf
        min_star_bh_AU = np.inf
        inner_unbound = False
        trajectory = []
        trajectory_times = []

        while gravity.model_time < end_time:
            if time.monotonic() - t_start > max_runtime:
                timed_out = True
                break

            target_t = min(gravity.model_time + dt, end_time)
            gravity.evolve_model(target_t)
            channel_from_gravity.copy()
            if record_trajectory: # record the positions of the particles at each step
                trajectory.append(particles.position.value_in(units.AU).copy())
                trajectory_times.append(gravity.model_time.value_in(units.yr))

            # star torn apart by either black hole (code's own collision check, plus a check at every step)
            d_star = min((particles[1].position - particles[0].position).length(),
                         (particles[1].position - particles[2].position).length())
            min_star_bh_AU = min(min_star_bh_AU, d_star.value_in(units.AU)) # update the minimum star-BH separation in AU seen so far
            if (collision_detection.is_supported() and collision_detection.is_set()) or d_star < r_disrupt: # check if the star is disrupted by either BH
                disrupted = True
                break

            # recompute the current kinetic, potential, and total energy of the system
            Ek = particles.kinetic_energy()
            Ep = particles.potential_energy()
            Etot = Ek + Ep

            r_in = (particles[1].position - particles[0].position).length() # compute the relative distance of the inner binary
            v_in = particles[1].velocity - particles[0].velocity # compute the relative velocity of the inner binary

            eps_in = (0.5 * v_in.dot(v_in) - constants.G * particles[0:2].mass.sum() / r_in).value_in(units.m**2 / units.s**2) # compute the specific orbital energy of the inner binary

            if eps_in > 0.0:
                inner_unbound = True

            e_out_energy, ecc_out, a_out = outer_orbit_energy_and_ecc(particles, G=constants.G) # compute the outer orbit energy, eccentricity, and semi-major axis
            e_out_val_J = e_out_energy.value_in(units.J)

            # update the minimum outer orbit energy and eccentricity seen so far
            if np.isfinite(e_out_val_J):
                min_e_out_J = min(min_e_out_J, e_out_val_J)
            if np.isfinite(ecc_out):
                min_ecc_out = min(min_ecc_out, ecc_out)

            # BH2 bound to an intact BH1+star pair, far enough away that the pair energies mean something
            sep_out = (particles[2].position - particles[0:2].center_of_mass()).length() # compute the separation of the outer body from the inner binary COM
            is_bound_step = (
                (e_out_energy < 0.0 | units.J) # outer orbit is bound
                and (Etot < 0.0 | units.J) # total energy of the system is negative
                and (0.0 <= ecc_out < 1.0) # outer orbit is elliptical
                and (eps_in < 0.0) # inner binary is bound
                and (sep_out > 10.0 * r_in) # outer body is sufficiently far from the inner binary
            )
            
            if is_bound_step:
                bound_steps += 1
                if (not captured) and (bound_steps >= min_bound_steps):
                    captured = True
                    capture_time = gravity.model_time - (min_bound_steps - 1) * dt
            else:
                bound_steps = 0

        # compute the final kinetic, potential, and total energy of the system
        Ek = particles.kinetic_energy()
        Ep = particles.potential_energy()
        Etot = Ek + Ep
        # compute the relative change in total energy of the system
        dE_val = to_float((Etot - Etot0) / abs(Etot0))
        t_final = gravity.model_time

        dist = np.sqrt(np.sum((particles[2].position - particles[0:2].center_of_mass())**2))

        try:
            final_inner = get_orbital_elements_from_binary(particles[0:2], G=constants.G)  # compute the final orbital elements of the inner binary
            final_a_inner_AU = float(final_inner[2].value_in(units.AU))
            final_e_inner = float(final_inner[3])
        except Exception:
            final_a_inner_AU = np.nan
            final_e_inner = np.nan

        if timed_out:
            timeout_row = build_timeout_row(
                run_name=run_name,
                solver_name=solver_name,
                int_idx=int_idx,
                trial_idx=trial_idx,
                b_out=b_out,
                v_inf=v_inf,
                phase_out=phase_out,
                inc_out=inc_out,
                axis_with_unit=axis_with_unit,
                disrupted=disrupted,
                captured=captured,
                capture_time=capture_time,
                t_peri=t_peri,
                t_final=t_final,
                min_star_bh_AU=min_star_bh_AU,
                inner_unbound=inner_unbound,
                min_e_out_J=min_e_out_J,
                min_ecc_out=min_ecc_out,
                dE_val=dE_val,
                final_a_inner_AU=final_a_inner_AU,
                final_e_inner=final_e_inner,
                timed_out=1.0,
                dist=dist,
            )
            if record_trajectory:
                return timeout_row, np.array(trajectory), np.asarray(trajectory_times)
            return timeout_row
        
        final_e_out_energy, final_ecc_out, final_a_out = outer_orbit_energy_and_ecc(particles, G=constants.G) # compute the final outer orbit energy and eccentricity

        outcome = classify_encounter( #classify encounter based on the final configuration and other criteria
            particles=particles,
            captured=captured,
            final_e_out_energy=final_e_out_energy,
            final_ecc_out=final_ecc_out,
            init_separation_au=init_separation_au,
            inner_unbound=inner_unbound,
        )

        # orbit of BH2 around the BH1+star pair at the end, if it is bound
        a_out_capture_AU, ecc_out_capture = np.nan, np.nan
        if outcome == "capture" and final_e_out_energy.value_in(units.J) < 0.0: 
            a_out_capture_AU, ecc_out_capture = final_a_out.value_in(units.AU), final_ecc_out # semi-major axis and eccentricity of the captured outer orbit

        try: # attempt to compute the final inner orbit elements
            final_inner = get_orbital_elements_from_binary(particles[0:2], G=constants.G) # compute the final orbital elements of the inner binary
            final_a_inner_AU = float(final_inner[2].value_in(units.AU))
            final_e_inner = float(final_inner[3])
        except Exception:
            final_a_inner_AU = np.nan
            final_e_inner = np.nan

        dist = np.sqrt(np.sum((particles[2].position - particles[0:2].center_of_mass())**2)) #distamce between outer bh and inner binary com
        
        row = { #results of the encounter simulation
            "run": run_name,
            "solver": solver_name,
            "int_idx": int_idx,
            "trial_idx": trial_idx,
            "b_AU": float(b_out.value_in(units.AU)),
            "v_inf_kms": float(v_inf.value_in(units.kms)),
            "phase_star_deg": float(phase_out.value_in(units.deg)),
            "inc_out_deg": float(inc_out.value_in(units.deg)),
            "axis_star_AU": float(axis_with_unit.value_in(units.AU)),
            "outcome": outcome,
            "disrupted": disrupted,
            "is_capture": 1.0 if outcome == "capture" else 0.0,
            "is_flyby": 1.0 if outcome == "flyby" else 0.0,
            "is_ejection": 1.0 if outcome == "ejection" else 0.0,
            "captured": captured, # BH2 bound to the pair at some point (temporary capture)
            "capture_time_yr": float(capture_time.value_in(units.yr)) if capture_time is not None else np.nan,
            "t_peri_yr": float(t_peri.value_in(units.yr)),
            "t_final_yr": float(t_final.value_in(units.yr)),
            "min_star_bh_AU": float(min_star_bh_AU),
            "inner_unbound": inner_unbound,
            "min_e_out_J": float(min_e_out_J),
            "min_ecc_out": float(min_ecc_out),
            "a_out_capture_AU": a_out_capture_AU,
            "ecc_out_capture": ecc_out_capture,
            "final_dE": dE_val,
            "final_a_inner_AU": final_a_inner_AU,
            "final_e_inner": final_e_inner,
            "timed_out": timed_out,
            "dist": dist.value_in(units.AU),
        }
        if record_trajectory:
            return row, np.array(trajectory), np.asarray(trajectory_times)
        return row
    finally:
        gravity.stop()