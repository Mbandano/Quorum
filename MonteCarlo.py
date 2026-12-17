import os
os.environ['OPENBLAS_NUM_THREADS'] = '4' 
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'

import numpy as np
from pennylane import numpy as np2
from scipy import integrate
from scipy.stats import rayleigh, uniform
from matplotlib import pyplot as plt
import pennylane as qml

# -------------------------
# internals
# -------------------------
#define the new interference signal function
def IntSig_full(B,H,theta=0,chi=0,d=0,gamma=1,Xi=0) :
  #Xn = B*np.exp(1j*chi)*d**(-gamma/2)*H*np.exp(1j*(theta+Xi))
  Xn = B*np.cos(theta)*d**(-gamma/2)*H
  return np.real(Xn), np.imag(Xn) #return the in phase and quadrature component sum


def IntSig(B,H,theta=0,chi=0,d=0,gamma=1,Xi=0) :
  #Xn = B*np.exp(1j*chi)*d**(-gamma/2)*H*np.exp(1j*(theta+Xi))
  Xn = B*np.cos(theta)*d**(-gamma/2)*H
  return np.real(Xn) #return the in phase and quadrature component sum

#MPS unitary approximation using the mpsprep dependency
def MPSUnitariesApprox(p,is_exact=True):
  from mpsprep import MatrixProductState, MatrixProductInitializer
  from mpsprep.helpers import (
    mean_fractional_entropy, coarse_truncate_s_vals,
    ranks_from_s_vals, state_fidelity,
    best_s_val_truncation_idx,
    truncate_s_vals, generate_target_state,
  )
  y_amp = p
  if abs( np.sum(y_amp**2) - 1) > 1e-4:
    print(np.sum(y_amp**2))
    raise Exception("Sorry, MPS needs a normalized vector")

  #print(f"Mean Fractional Entropy of Target: {mean_fractional_entropy(y_amp):.5f}")
  y_tensor = y_amp.reshape((2,)*int(np.log2(len(p))), order="F")
  MPS_cores_exact, s_vals_exact = MatrixProductState.svd_decompose(y_tensor)
  coarse_truncated_s_vals = coarse_truncate_s_vals(s_vals_exact)
  coarse_truncated_ranks = ranks_from_s_vals(coarse_truncated_s_vals)
  MPS_cores_exact, s_vals_exact = MatrixProductState.svd_decompose(y_tensor, truncate_ranks=coarse_truncated_ranks)
  MPS_exact = MatrixProductState(MPS_cores_exact)
  MPS_exact.right_normalize("F")
  y_mps_exact = MPS_exact.get_all_amplitudes()

  #print(f"State Fidelity (Exact): {state_fidelity(y_amp, y_mps_exact):.5f}")

  max_ratio_idx = best_s_val_truncation_idx(s_vals_exact)
  truncated_s_vals = truncate_s_vals(s_vals_exact, max_ratio_idx)
  truncated_ranks = ranks_from_s_vals(truncated_s_vals)
  MPS_cores_approx, s_vals_approx = MatrixProductState.svd_decompose(y_tensor, truncate_ranks=truncated_ranks)
  while True:
      s_vals_approx = coarse_truncate_s_vals(s_vals_approx)
      max_ratio_idx = best_s_val_truncation_idx(s_vals_approx)
      truncated_s_vals = truncate_s_vals(s_vals_approx, max_ratio_idx)
      truncated_ranks = ranks_from_s_vals(truncated_s_vals)
      #print(f"Ranks: {truncated_ranks}")
  
      MPS_cores_approx, s_vals_approx = MatrixProductState.svd_decompose(y_tensor,
                                                                         truncate_ranks=truncated_ranks)
  
      MPS_approx = MatrixProductState(MPS_cores_approx)
      MPS_approx.right_normalize("F")
  
      y_mps_approx = MPS_approx.get_all_amplitudes()
  
      #print(f"State Fidelity : {state_fidelity(y_amp, y_mps_approx):.5f}")
      if np.all(truncated_ranks < 3):
          break
  
  if (is_exact == True) :
    MPI_approx = MatrixProductInitializer(MPS_exact)
  else:
    MPI_approx = MatrixProductInitializer(MPS_approx)
  unitaries_approx = MPI_approx.gate_unitaries(False)
 
  return unitaries_approx

# QAE using Pennylane's ready to go functions
def QAE(probs,n,m,r_rotations,flag):
  #print(n,m,len(probs))
  N = 2 ** n
  
  a_wires = range(m)
  wires = range(m + 1)
  target_wire = m
  estimation_wires = range(m + 1, n + m + 1)

  dev = qml.device("default.qubit", wires=(n + m + 1))
  def UC(wires,probs):
      unitaries = MPSUnitariesApprox(probs,False)
      for z, U in enumerate(unitaries):
        qml.QubitUnitary(U, wires=   list ( m-1-np.arange(z-1+int(np.log2(U.shape[-1])),z-1,-1))  ) 
          
  def fn():
      from pennylane.templates.state_preparations.mottonen import (
      _apply_uniform_rotation_dagger as r_unitary,
      )
      if flag==True :
        UC(a_wires[::-1],np.sqrt(probs))
      else :
        qml.templates.MottonenStatePreparation(np.sqrt(probs), wires=a_wires)  
      r_unitary(qml.RY, r_rotations, control_wires=a_wires[::-1], target_wire=target_wire)
  @qml.qnode(dev)
  def qst():
    fn()
    return qml.probs(estimation_wires) 
  
  @qml.qnode(dev)
  def qmc():
      qml.quantum_monte_carlo(qml.compile(fn,basis_set=(["CNOT","RX","RY","RZ"])), wires, target_wire, estimation_wires)()
      return qml.probs(estimation_wires)
  
  specs = qml.specs(qml.compile(qmc,basis_set=(["CNOT","RX","RY","RZ"])))()

  print("Circuit depth:", specs)

  phase_estimated = np.argmax(qmc()[:int(N/2 )]) / N
  return (1 - np.cos(np.pi * phase_estimated)) / 2

#Classical Monte Carlo
def RandXn(N_snapshots,NILT_,xmin=500,xmax=3000,gamma=2.27,sigma=4,B=1) :
  """ Returns N_snapshot samples of sum_NILT (Xn)  """

  if NILT_<1 :
    raise ValueError("NILT must be > 1")
  total_number =  N_snapshots*NILT_
  # distances normally distributed in a sector of radius from xmin to xmax
  distances_ = np.sqrt( (xmax**2 - xmin**2) * np.random.rand(total_number) + xmin**2 )
  #angles uniformly distributed between zero and 2pi
  theta_ = 2*np.pi*np.random.rand(total_number)
  chi_ =  2*np.pi*np.random.rand(total_number)
  Xi_ = 2*np.pi*np.random.rand(total_number)
  #the fast fading amplitude H Rayleigh distributed with sigma the fading
  H_ = np.random.rayleigh(sigma,total_number) 

  #Gets the signal for all instances
  y = IntSig(B,H_,theta_,chi_,distances_,gamma,Xi_)
  
  #reshape the array as N ILTxN Snapshots
  Xn0 = np.reshape(y, (NILT_, N_snapshots))
  
  #sum over the ILTs to get the total signal per snapshot
  Xn = np.sum(Xn0,1)  
  return Xn

#Characteristic function from Monte Carlo
def ChFun(Xn,omega_array):
  """ Computes the characteristic function as Monte Carlo expectation value """
  e_Xn = np.array([ np.sum(np.exp(1j*Xn*w))/len(Xn) for w in omega_array])
  return e_Xn

#Characteristic function from multivariate integral
def MultiInt(NILT,omega_array,xmin=500,xmax=3000,gamma=2.27,sigma=4,B=1,steps=[20,20,20]):
  if NILT<1 :
    raise ValueError("NILT must be > 1")
  from scipy.stats import rayleigh, uniform
  from scipy import integrate
  #limits of integration
  d_ = np.linspace(xmin,xmax,steps[0]) #distances
  H_ = np.linspace(0,3*sigma,steps[1]) #Rayleigh fading
  omega_ = np.linspace(0,2*np.pi,steps[2], endpoint=False) #angles
  dv, Hv, Ov = np.meshgrid(d_,H_,omega_) #make a 3D meshgrid
  #probabilites
  # the probability pd is multiplied by the distance (dv) 
  # because the integral is actually a 2d integral on a disc in this example
  # so there is a factor 2*pi*d 
  pd = 2/(xmax**2-xmin**2)*dv 
  pH = rayleigh.pdf(Hv,scale=sigma)
  pO = uniform.pdf(Ov, loc=0, scale=2*np.pi)
  #delta steps
  deltad=(xmax-xmin)/steps[0]
  deltaH=3*sigma/steps[1]
  deltaOmega = 2*np.pi/steps[2]
  #integrand value calculation 
  y = IntSig(B,Hv,Ov,Ov,dv,gamma)
  #plt.plot(np.sort(np.reshape(y,np.size(y))),'x')
  #Zfun = np.array([np.exp(1j*y*w)* pd*pH*pO*deltaOmega*deltad*deltaH for w in omega_array])
  #basesum=np.sum(np.sum(np.sum(Zfun,1),1),1)
  W = (pd * pH * pO * deltad * deltaH * deltaOmega).ravel()  # real weights
  phi = np.exp(1j * np.outer(np.asarray(omega_array), y.ravel()))  # (n_omega, n_cells)
  basesum = phi @ W
  # integral normalization
  # normalize the max to unity
  # because the chfun is a normalized quantity
  integral = basesum/max(abs(basesum)) 
  return integral


#expectation value approximate
def ChFunApprox(NILT,omega_array,xmin=500,xmax=3000,gamma=2.27,sigma=4,B=1):
    pd = 2/(xmax**2-xmin**2) 
    def ChFunX(distance,omega):
        return distance* np.exp(-omega**2*B**2*distance**(-gamma) * sigma**2 / 4)
    e_Xn = np.array([ integrate.quad( lambda distance : ChFunX(distance,omega), xmin, xmax)[0] for omega in omega_array])
    return pd*e_Xn

#discretizes a real array 
def discrete_sum(x,nbits=8) :
  m = min(x)
  M = max(x)
  b=(2**nbits-1)
  x_prime = (x-m)/(M-m)*b
  r = sum(np.floor(x_prime))
  return r*(M-m)/b+m*len(x)

###########################################################
###########################################################



def MainQE(NILT,omega_array_c,xmin=500,xmax=3000,gamma=2.27,sigma=4,B=1,steps=[2,2,2], nbits_discrete=4):
  """ makes discrete sums over nbits_discrete qubits 
      somewhat mimicking the results of a noiseless QAE """
  omega_array = omega_array_c[np.where(omega_array_c>=0)]
     #for internal use only
  def postprocess(y):
    z = np.append(np.conj(np.flip(y)),y)
    z_prime = z/max(np2.abs(z))
    return z_prime 
    
  from scipy.stats import rayleigh, uniform
  #limits of integration
  d_ = np2.linspace(xmin,xmax,steps[0]) #distances
  H_ = np2.linspace(0,3*sigma,steps[1]) #Rayleigh fading
  omega_ = np2.linspace(0,2*np2.pi,steps[2]) #angles
  dv, Hv, Ov = np2.meshgrid(d_,H_,omega_) #make a 3D meshgrid
  #probabilites
  pd = 2/(xmax**2-xmin**2)*dv #uniform circle distribution for now
  pH = rayleigh.pdf(Hv,scale=sigma)
  pO = uniform.pdf(Ov, loc=0, scale=2*np.pi)
  #delta steps
  deltad=(xmax-xmin)/steps[0]
  deltaH=3*sigma/steps[1]
  deltaOmega = 2*np2.pi/steps[2]
  #integrand value calculation 
  y = IntSig(B,Hv,Ov,Ov,dv,gamma)  
  #flatten out y and dv
  Y_flat  = np2.reshape(y, np2.prod(steps)  )
  dv_flat = np2.reshape(dv,np2.prod(steps)  )
  pH_flat = np2.reshape(pH,np2.prod(steps) )
  pO_flat = np2.reshape(pO,np2.prod(steps)  )
  probs_ = pH_flat * pO_flat * dv_flat *deltaOmega*deltad*deltaH
  probs_ = probs_ / np2.sum(probs_)
  print("Sum of probabilites = %1.3f, Array lenght = %i"%(np2.sum(probs_),len(probs_)))

  ch_fun=[]
  fmin = -1
  fmax = 1
  for w in omega_array:

    #simulated QAE sum
    #preal = probs_ * ( ( np2.cos(Y_flat*w) - fmin ) / (fmax - fmin) /2 )
    preal = probs_ * np2.cos(Y_flat*w) 
    g_real = discrete_sum(preal,nbits_discrete)
    
    #pimag = probs_ * ( ( np2.sin(Y_flat*w)* - fmin ) / (fmax - fmin) /2 )
    pimag = probs_ * np2.sin(Y_flat*w) 
    g_imag = discrete_sum(pimag,nbits_discrete)

    ch_fun = np.append(ch_fun,g_real+1j*g_imag)
  processed_ch_fun = postprocess(ch_fun)
  return processed_ch_fun

def MainQE2(NILT,omega_array_c,xmin=500,xmax=3000,gamma=2.27,sigma=4,B=1,steps=[2,2,2], nbits_discrete=4, mps_flag=False):
  """ This implements QAE using Pennylane's built-in functions """
  #for internal use only
  def postprocess(y):
    z = 1-2*np.real(y) + 1j*(1-2*np.imag(y))
    z = np.append(np.conj(np.flip(z)),z)

    z_prime = z/max(np2.abs(z))
    return z_prime
  
  omega_array = omega_array_c[np.where(omega_array_c>=0)]

  from scipy.stats import rayleigh, uniform
  import time
  #limits of integration
  d_ = np2.linspace(xmin,xmax,steps[0]) #distances
  H_ = np2.linspace(0,3*sigma,steps[1]) #Rayleigh fading
  omega_ = np2.linspace(0,2*np2.pi,steps[2]) #angles
  dv, Hv, Ov = np2.meshgrid(d_,H_,omega_) #make a 3D meshgrid
  #probabilites
  pd = 2/(xmax**2-xmin**2)*dv #uniform circle distribution for now
  pH = rayleigh.pdf(Hv,scale=sigma)
  pO = uniform.pdf(Ov, loc=0, scale=2*np.pi)
  #delta steps
  deltad=(xmax-xmin)/steps[0]
  deltaH=3*sigma/steps[1]
  deltaOmega = 2*np2.pi/steps[2]
  #integrand value calculation 
  y = IntSig(B,Hv,Ov,Ov,dv,gamma)  
  #flatten out y and dv
  Y_flat  = np2.reshape(y, np2.prod(steps)  )
  dv_flat = np2.reshape(dv,np2.prod(steps)  )
  pH_flat = np2.reshape(pH,np2.prod(steps) )
  pO_flat = np2.reshape(pO,np2.prod(steps)  )
  probs_ = pH_flat * pO_flat * dv_flat *deltaOmega*deltad*deltaH
  probs_ = probs_ / np2.sum(probs_)
  print("Sum of probabilites = %1.3f, Array lenght = %i"%(np2.sum(probs_),len(probs_)))
  #define the real and imaginary parts of the integral Zfun = np.array([np.exp(1j*y*w)*dv* pd*pH*pO*deltaOmega*deltad*deltaH for w in omega_array])

  ch_fun=[]
  fmin = 0
  fmax = 1
  start_time = time.perf_counter()

  from tqdm import tqdm
  for w in tqdm(omega_array):
    # Defines the RY rotations as a function of Y_flat
    M = len(Y_flat)
    r_rotations_real = np.array([Y_flat[i]*w for i in range(M)])
    r_rotations_imag = np.array([(np.pi/2-Y_flat[i]*w) for i in range(M)])
    
    # performs actual QAE sum
    g_real = QAE(probs_,nbits_discrete,int(np.log2(M)),r_rotations_real,mps_flag)
    g_imag = QAE(probs_,nbits_discrete,int(np.log2(M)),r_rotations_imag,mps_flag)

    #appends to chfun for this omega
    ch_fun = np.append(ch_fun,g_real+1j*g_imag)

  # applies normalization
  processed_ch_fun = postprocess(ch_fun)
  end_time = time.perf_counter()
  elapsed_time = end_time - start_time
  print(f"Elapsed time: {elapsed_time:.6f} seconds")
  return processed_ch_fun


# -------------------------
# Plotting helpers
# -------------------------


def plot_montecarlo(Xn, label_):
    h,e = np.histogram(abs(Xn),bins="auto",density=1)
    nv = np.trapezoid(np.abs(e[1:len(e)]),h) 
    plt.semilogy(e[1:len(e)],h,'.',label=label_)
    return

def plot_interference(iQE, NILT, omega_array, label_, mxn):
    Nn = len(omega_array)

    # DFT period in the conjugate (x) variable:
    # x-period = 2*pi/domega, with domega = omega_array[1]-omega_array[0].
    # This formula is only correct for a UNIFORM omega grid; for a
    # dB-spaced grid the axis labels would be wrong (shape still ok).
    Xmax = 2.0*np.pi*(Nn-1)**2/Nn / max(omega_array)
    # Note: (Nn-1)^2/Nn/max(omega_array) == (Nn-1)/max(omega_array)
    # == 1/domega, so Xmax == 2*pi/domega.

    # Visible x-axis: right half of the (even) density, 0 .. Xmax/2.
    x_axis = np.linspace(0, Xmax/2, Nn)

    # FFT of the aggregate CF -> unnormalised density on the x grid.
    # (FFT pair used: f2[k] corresponds to x_k = 2*pi*k/domega.)
    f2 = np.fft.fft(iQE**NILT)

    # Keep only points inside the visible window |x| <= mxn.
    f_index = np.where(np.abs(x_axis) <= mxn)
    f2_ = f2[f_index]
    x_axis1 = x_axis[f_index]

    # Normalise so the visible window integrates to 1.
    # CAVEAT: integrates only over the visible window, not the full
    # period; if the tail beyond mxn is non-negligible, the plotted
    # curve is normalised to < 1 in total.
    intvalue1 = np.trapezoid(np.abs(f2_.real), x_axis1)

    plt.semilogy(x_axis1, np.abs(f2_)/intvalue1, '--', label=label_)
    return



def empirical_cdf(X, t_grid):
    """Empirical CDF F(t) = (1/n) * sum_i 1[X_i <= t].

    Parameters
    ----------
    X      : 1-D array of Monte Carlo samples of the SAME variable and in
             the SAME UNITS as the CF used in gil_pelaez_cdf
             (dB if Phi was built from I_dB, linear power otherwise).
             If your MC samples the total power |S|^2 = I^2 + Q^2, do NOT
             compare against Gil-Pelaez (that inverts the 1-D law of I);
             compare against the Hankel inversion instead.
    t_grid : 1-D array of evaluation points (the x-axis of the figure).

    Returns
    -------
    F     : array, F(t) on t_grid (values in [0, 1]).
    counts: array, number of samples <= t at each point (n * F).
    """
    X = np.asarray(X, dtype=float).ravel()
    t_grid = np.asarray(t_grid, dtype=float)
    # Sorted-sample form: F(t_j) = (number of X_i <= t_j) / n
    Xs = np.sort(X)
    counts = np.searchsorted(Xs, t_grid, side="left")   # X_i <= t_j
    F = counts / Xs.size
    return 1.0-F, counts


