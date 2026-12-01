
import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination


class SystemParameters:
    C_product, h_product, O_product = 5, 0.05, 1000
    C_A, O_Man, A_Man, H_Man, C_Man, H_product = 5, 500, 350, 0.02, 35, 0.06
    C_Reu, A_Reu, O_Reu = 5, 300, 400
    H_Rem = np.array([0.01, 0.03, 0.01, 0.02, 0.03, 0.01])
    S_reu = 6
    C_Rem, c_rem, A_Rem, O_Rem = 5, 7, 300, 200
    H_Ref = np.array([0.02, 0.01, 0.04, 0.03, 0.01, 0.02])
    S_rem = 6
    C_R, D_R, C_Q, H_R, C_Disp = 30, 20, 10, 0.05, 5
    d, d_A, r_A, r_A_prime, a_A, n = 50000, 170000, 60000, 60000, 70000, 6
    E1, E4, E5 = 0.75, 0.12, 0.25
    E2 = np.array([0.20, 0.20, 0.21, 0.25, 0.15, 0.12])
    E3 = np.array([0.30, 0.30, 0.25, 0.32, 0.35, 0.40])
    C_j_Reu = np.array([0.60, 0.20, 0.50, 0.40, 0.22, 0.35])
    C_j_Rem = np.array([0.05, 0.16, 0.90, 0.70, 0.45, 0.65])


def calculate_total_cost(x):
    p = SystemParameters()
    q, q_d, m = x
    d, d_A, n = p.d, p.d_A, p.n
    E1, E2, E3, E4, E5 = p.E1, p.E2, p.E3, p.E4, p.E5

    m_prime = np.floor(E1*m*q/q_d) if q_d > 0 else 0
    m1 = np.floor(E4*E1*m) if q > 0 else 0
    m2 = np.floor(E5*E1*m) if q > 0 else 0
    m3 = np.floor(m*(1-(E4+E5)*E1)) if q > 0 else 0

    pi1 = (
        p.C_R*E1*m*q + p.C_Q*n*E1*m*q + p.D_R*E1*m*q
        + p.H_R*(
            0.5*m*(q/d)*E1*d*((m*q/d)-(E1*m*q/d_A))
            + m*(q/d)*(E1*d*q_d/d_A)
            + m*(q/d)*(E1*m*q-E1*d*((m*q/d)-(E1*m*q/d_A))-E1*d*(q_d/d_A))
            - m_prime*(E1*d*q_d**2/(2*d_A))
        )
        + sum(
            p.C_j_Reu[j]*0.5*(E1*m*q/d_A)*E2[j]*d_A*(E1*m*q/d_A)
            + p.C_j_Rem[j]*0.5*(E1*m*q/d_A)*E3[j]*d_A*(E1*m*q/d_A)
            for j in range(n)
        )
        + p.C_Disp*np.sum(E1*m*q-(E2+E3)*E1*m*q)
    )

    pi_M1 = (
        p.C_Reu*np.sum(E2*E1*m*q) + p.C_A*E4*E1*m*q
        + p.A_Reu + p.O_Reu
        + sum(
            p.H_Rem[j]*m1*(q/d)*(n*0.5*E4*E1*m*q+(E2[j]-E4)*E1*m*q)
            - p.S_reu*(E2[j]-E4)*E1*m*q
            for j in range(n)
        )
    )

    pi_M2 = (
        p.C_Rem*np.sum(E3*E1*m*q) + (p.C_A+p.c_rem)*E5*E1*m*q
        + p.O_Rem + p.A_Rem
        + sum(
            p.H_Ref[j]*m2*(q/d)*(n*0.5*E5*E1*m*q+(E3[j]-E5)*E1*m*q)
            - p.S_rem*(E3[j]-E5)*E1*m*q
            for j in range(n)
        )
    )

    X_new = m*q*(1-(E4+E5)*E1)

    pi_M3 = (
        p.C_A*X_new + p.O_Man + p.A_Man
        + p.H_Man*n*0.5*m3*(q/d)*X_new
        + p.C_Man*n*X_new
    )

    pi2_holding = p.H_product*(
        (m*q/(2*d))*(
            2*q
            + (p.r_A-d)*(E4*E1*m*q/p.r_A)
            + (p.r_A_prime-d)*(E5*E1*m*q/p.r_A_prime)
            + (p.a_A-d)*(X_new/p.a_A)
        ) - m*q**2/(2*d)
    )

    pi2 = pi_M1 + pi_M2 + pi_M3 + pi2_holding

    pi3 = p.C_product*m*q + p.h_product*m*q**2/(2*d) + p.O_product

    total_cost = pi1 + pi2 + pi3
    cost = (d/(m*q))*total_cost if m*q > 0 else np.inf

    return cost, m_prime, m1, m2, m3


class OptimizationProblem(Problem):
    def __init__(self):
        super().__init__(
            n_var=3, n_obj=1, n_constr=0,
            xl=np.array([0.1, 0.1, 1.0]),
            xu=np.array([1000.0, 135.0, 1000.0])
        )

    def _evaluate(self, X, out, *args, **kwargs):
        X[:, 2] = np.round(X[:, 2])
        out["F"] = np.array([
            calculate_total_cost(x)[0] for x in X
        ]).reshape(-1, 1)


# Differential Evolution
algorithm = DE(
    pop_size=200,
    sampling=FloatRandomSampling(),
    variant="DE/rand/1/bin",
    CR=0.8,
    F=0.7,
    dither="vector"
)

# Run optimization with generation-wise terminal output
res = minimize(
    OptimizationProblem(),
    algorithm,
    get_termination("n_gen", 1000),
    seed=1,
    verbose=True
)

# Final results
q, q_d, m = res.X
m = round(m)
cost, m_prime, m1, m2, m3 = calculate_total_cost([q, q_d, m])

print("\n========== FINAL OPTIMIZATION RESULTS ==========")
print(f"Minimum Total Cost = {cost:.6f}")
print(f"Optimal q           = {q:.4f}")
print(f"Optimal q_d         = {q_d:.4f}")
print(f"Optimal m           = {m}")
print(f"m_prime             = {m_prime:.0f}")
print(f"m1                  = {m1:.0f}")
print(f"m2                  = {m2:.0f}")
print(f"m3                  = {m3:.0f}")
print("================================================")
