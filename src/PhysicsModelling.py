#####################################################################################
# Generalised Imports (Define Imports within this Section)
#####################################################################################

import numpy 

#####################################################################################

#####################################################################################
# Generalised Functions (Functions that are used across several Tasks defined here):
#####################################################################################

def ExampleGeneralFunction(): return None

#####################################################################################




#####################################################################################
# TASK 1: Mathematical Derivation & Operator Splitting
#####################################################################################
# Assigned to: Junayd. K
#####################################################################################

def strang_split_step(psi, V, K2, dt, hbar = 1.0, m = 1.0, kinetic_step = None): 

#####################################################################################

    """

    Advance psi by one time step dt using Strang operator splitting.

    The exact evolution is psi(t + dt) = exp(-i H dt / hbar) * psi(t), H = T + V
    T and V do not commute, so we approximate:

        exp(-i H dt / hbar) = exp(-i V / 2hbar) * exp(-i T dt / hbar) * exp(-i V dt / 2hbar)

    This has errors O(dt^3) per step (O(dt^2) overall)

    V is diagonal in position space -> multiply by phase
    T is diagonal in momentum space -> multiply by phase in Fourier space
    convert between position and momentum space using FFTs
    every factor is unitary, so the norm of psi is preserved

    Parameters
    -----------

    psi : 2D complex array - the wavefunction itself
    V   : 2D real array - potential on the same (x, y) grid as psi
    K2  : 2D real array, kx^2 + ky^2 on the FFT momentum grid
    dt  : time step
    kinetic_step : optional function f(psi, dt) -> psi
    """
    half_V = numpy.exp(-1j * V * dt / (2 * hbar))

    # Apply the potential energy operator (the first V/2 step) for half a time step

    psi = half_V * psi

    # Apply the kinetic energy operator (the T step [momentum-space step]) for a full time step, either using the default FFT method or a function taken from Task 3
    
    if kinetic_step == None:
        # for clarity on this step, note that T = p^2 / (2 m) = hbar^2 k^2 / (2 m), so the kinetic energy operator is exp(-i T dt / hbar) = exp(-i hbar k^2 dt / (2 m))
        kin = numpy.exp(-1j * hbar * K2 * dt / (2 * m))
        psi = numpy.fft.ifft2(kin * numpy.fft.fft2(psi))
    else:
        psi = kinetic_step(psi, dt)

    # Apply the potential energy operator (the second V/2 step) for half a time step    

    psi = half_V * psi
    
    return psi
    



#####################################################################################
# TASK 2: 2D Spatial Grid & Wave Packet Initialization
#####################################################################################
# Assigned to: Zara. I
#####################################################################################

def ReasonableFunctionNameForTask2(): return None

#####################################################################################





#####################################################################################
# TASK 3: Momentum Space Kinetic Propagation
#####################################################################################
# Assigned to: Mohamed Malik, Abdur.M
#####################################################################################

def ReasonableFunctionNameForTask3(): return None

#####################################################################################





#####################################################################################
# TASK 4: Modular Potential Energy Framework
#####################################################################################
# Assigned to: Carlton.C
##################################################################################### 
# potentials can either be called from the potential function or called individually 


def potential(potential_type, grid, **kwargs):
    """
    Returns a potential energy grid from the specified potential and a 2D numpy array
    """
    functions = {
        'harmonic_oscillator': harmonic_oscillator_potential,
        'well': well_potential,
        'double_well': double_well_potential,
        'circular_wire': circular_wire_potential
    }

    if potential_type in functions:
        return functions[potential_type](grid, **kwargs)
    else:
        raise ValueError(f"Incorrect function name: '{potential_type}' is not a valid potential type")
    

def harmonic_oscillator_potential(grid, m, omega):
    x_grid, y_grid = grid
    V = 0.5 * m * omega**2 * (x_grid**2 + y_grid**2)
    return V

def well_potential(grid, x_bounds, y_bounds, potential_in, potential_out):
    x_grid, y_grid = grid
    boundaries = (x_bounds[0] <= x_grid) & (x_grid <= x_bounds[1]) & (y_bounds[0] <= y_grid) & (y_grid <= y_bounds[1])
    V = numpy.where(boundaries, potential_in, potential_out)
    return V

def double_well_potential(grid, amplitude, minima, m, omega):
    x_grid, y_grid = grid
    V = amplitude*(x_grid**2 - minima**2)**2 + 0.5*m*omega**2 * y_grid**2
    return V

def circular_wire_potential(grid, r, k):
    x_grid, y_grid = grid
    distance = numpy.sqrt(x_grid**2 + y_grid**2)
    V = k * (distance - r)**2
    return V

#####################################################################################