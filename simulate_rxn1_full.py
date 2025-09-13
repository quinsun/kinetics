import numpy as np
import pandas as pd
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import math

def simulate(t, y0, par):
    """
    E+S = ES = E+P # AnalyticalBiochem 130,134-145 (1983): eq 8
    S+ES+P=S0+P0 -> ES=S0+P0-S-P
    E+ES=E0 -> E=E0-ES=E0-S0-P0+S+P
    """
    k1, k_1, k2, k_2 = par
              
    def dy_dt(y, t):  # P + A = PA
        S, P = y[0:2]
        dS = -k1*(E0-S0-P0+S+P)*S+k_1*(S0+P0-S-P) #-k1*E*S+k_1*ES
        dP = k2*(S0+P0-S-P)-k_2*(E0-S0-P0+S+P)*P #k2*ES-k_2*E*P
        #dE = -k1*E*S+k_1*ES+k2*ES-k_2*E*P
        #dES = k1*E*S-k_1*ES-k2*ES+k_2*E*P
        return [dS,dP]
    
    def jacobian(y,t):
        S, P = y[0:2]
        return [[-k1*(E0-S0-P0+P)-2*k1*S-k_1,-k1*S-k_1],\
                [-k2-k_2*P,-k2-k_2*(E0-S0-P0+S)-2*k_2*P]]

        
    # integrate
    S0,E0,P0 = y0
    y0 = [S0,P0]
    ds, info = odeint(dy_dt, y0, t, full_output=True) #Dfun=jacobian, \

    return ds


if __name__ == "__main__":
    '''
   fk506->fkbp12: ka 6*10**5 /M*s; kd 1*10**(-3) /s
   CN->fkbp12:fk506: ka 10**5.8 /M*s; kd 10**(-4) /s
   '''
    
    import time
    data = pd.ExcelFile('A250904_S7a_QS.xlsx')
    df = data.parse(1)
    t = df.T_min.values
    
    E0 = 2.35*10**(-3)
    S0 = df.S_mM[0]*1000
    P0 = df.P_mM[0]*1000
    y0 = [S0,E0,P0]

    k1, k_1, k2, k_2 = 600,600,540,600
    par = [k1, k_1, k2, k_2]

    start = time.time()
    sim = simulate(t,y0,par)
    end = time.time()
    print("The time of simulation with Jacobian is :",
      (end-start) * 10**3, "ms")
##    
##    plt.plot(t,yE, 'k-',label="Exp")
##    plt.plot(t,sim, '-', label="Python")
##    plt.legend()
##    plt.savefig("simulate_ch2_s2.png")
##    plt.show()
##
