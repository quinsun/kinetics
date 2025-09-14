import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import least_squares
from simulate_rxn1_full import simulate
import corner

def simulate0(t, par):
    k1, k_1, k2, k_2 = par     
    y = simulate(t, y0, par).reshape(-1)
    return y
 
def residuals(par):
    yP = simulate0(t,par)
    print(((yP-yE)**2).mean())
    return yP-yE
   
def leastSqLog(t, yE, y0, par):
    """
    t - time poitns, yE - exp data,
    conc - analyte, inj - injection time (11),
    par: ptcA, ptcL, pkaA, pkdA, pkaL, pkdL, rmax, five bulk index
    initial value
    """            
    return least_squares(residuals, par, method='trf')


if __name__ == "__main__":
    import time
    data = pd.ExcelFile('A250904_S7a_QS.xlsx')
    df = data.parse(1)
    dataN = df.shape[0]
    t = df.T_min.values
    
    E0 = 2.35*10**(-3)
    S0 = df.S_mM[0]*1000
    P0 = df.P_mM[0]*1000
    y0 = [S0,E0,P0]


    plt.plot(t,1000*df['S_mM'], 'ro',label="R5P")
    plt.plot(t,1000*df['P_mM'], 'bo',label="Ru5P")
    plt.legend()
    plt.xlim([0,1200])
    plt.xlabel('Time (min)')
    plt.ylabel('concentration ($\mu$M)')
    plt.savefig("result/PIrxn.png",transparent=True)
    plt.close()



    k1, k_1, k2, k_2 = 600,60000,300000,600
    par = [k1, k_1, k2, k_2]
    yE = 1000*df[['S_mM','P_mM']].values.reshape(-1)

    start = time.time()    
    mod = leastSqLog(t, yE, y0, par)
    end = time.time()
    print("The time of simulation with Jacobian is :",\
          (end-start) * 10**3, "ms")




    pp = mod['x']

    tt =  np.linspace(0, 1200, num=201)
    yP = simulate(tt,y0,pp)

    plt.plot(t,1000*df['S_mM'], 'ro',label="R5P")
    plt.plot(t,1000*df['P_mM'], 'bo',label="Ru5P")
    plt.plot(tt,yP[:,0], 'r-')
    plt.plot(tt,yP[:,1], 'b-')
    plt.legend()
    plt.xlim([0,1200])
    plt.xlabel('Time (min)')
    plt.ylabel('concentration ($\mu$M)')
    plt.savefig("result/PIrxn_fit.png")
    plt.close()




    dof = len(df)*2-pp.size # degrees of freedom
    resV = np.sum(mod.fun**2)/dof #residual_variance
    pcov = np.linalg.inv(np.dot(mod.jac.T, mod.jac))*resV #covariance matrix
    cv = np.sqrt(np.diag(pcov))/pp #coefficient of variation
    diag = np.sqrt(np.diag(np.diag(pcov)))
    gaid = np.linalg.inv(diag)
    pcor = gaid @ pcov @ gaid #correlation matrix

    plt.imshow(np.log10(np.abs(pcor)))
    plt.xticks(range(len(pp)),labels=["k1",'k_1','k2','k_2'])
    plt.yticks(range(len(pp)), labels=["k1",'k_1','k2','k_2'])
    plt.colorbar()
    plt.savefig("result/pcor.png")
    plt.close()


    rnames = ["k1",'k_1','k2','k_2']
    df = pd.DataFrame({'coef':pp, 'se':np.sqrt(np.diag(pcov))}, index=rnames)
    df = df.join(pd.DataFrame(pcor,columns=rnames,index=rnames))
    df.to_csv("result/parameters.csv")

    # Generate samples from the multivariate normal distribution
    samples = np.random.multivariate_normal(pp, pcov, size=20000)
    # Create corner plot for four parameters
    fig = corner.corner(samples, labels=["k1", "k_1", "k2", "k_2"],
                        show_titles=True,
                        contour_kwargs={'colors': 'blue'},  # Change 'blue' to your
                        contour_levels=[0.68, 0.95, 0.997],
                        fill_contours=True)  # Fill the contours with color)

    plt.savefig("result/confidenceContours.png")
    plt.close()
        

