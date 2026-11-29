"""The sampled protocol on the critical Ising chain at n = 3, 4, one fixed seed. Run: python tfim_end_to_end.py"""
import json
import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from many_body import tfim, ground_state, traceless, var_O, beta_depol
from mc_depol import run_depol
SEED, RUNS, SHOTS, P, SIZES = (2026, 40, 250000, 0.9, (3, 4))
CACHE = os.path.join(HERE, 'tfim_end_to_end.json')

def simulate(seed=SEED, runs=RUNS, shots=SHOTS, p=P, sizes=SIZES):
    """Run the protocol at each n; compare mean and variance with the exact values."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        d = 2 ** n
        H = tfim(n, 1.0, 1.0)
        _, psi = ground_state(H)
        rho = np.outer(psi, psi)
        O0 = traceless(H, d)
        beta = float(np.real(beta_depol(d, p)))
        true = float(np.real(np.trace(H @ rho)))
        exact = float(np.real(var_O(O0, rho, beta, d)))
        E = run_depol(rho, O0, d, p, beta, shots, runs, rng)
        x = E.ravel()
        mean = float(x.mean())
        var = float(x.var(ddof=1))
        se_mean = float(np.sqrt(var / x.size))
        m4 = float(((x - mean) ** 4).mean())
        se_var = float(np.sqrt(max(m4 - var ** 2, 0.0) / x.size))
        run_means, run_vars = (E.mean(axis=1), E.var(axis=1, ddof=1))
        rows.append(dict(n=n, d=d, true_mean=true, exact_variance=exact, mean=mean, variance=var, mean_deviation_in_standard_errors=(mean - true) / se_mean, variance_relative_deviation=var / exact - 1, variance_relative_standard_error=se_var / exact, variance_deviation_in_standard_errors=(var - exact) / se_var, mean_standard_error=se_mean, mean_standard_error_from_runs=float(run_means.std(ddof=1) / np.sqrt(runs)), variance_relative_standard_error_from_runs=float(run_vars.std(ddof=1) / np.sqrt(runs) / exact)))
    return dict(seed=seed, runs=runs, shots_per_run=shots, p=p, rows=rows)

def result():
    """The run, computed once and kept in tfim_end_to_end.json beside this file."""
    if os.path.exists(CACHE):
        with open(CACHE) as fh:
            return json.load(fh)
    out = simulate()
    with open(CACHE, 'w') as fh:
        json.dump(out, fh, indent=1)
    return out

def main():
    """Print the comparison."""
    out = result()
    print('seed %d, %d runs of %d shots at each n, depolarizing p = %.1f' % (out['seed'], out['runs'], out['shots_per_run'], out['p']))
    for r in out['rows']:
        print('n = %d   tr(H rho) = %.6f   exact variance = %.4f' % (r['n'], r['true_mean'], r['exact_variance']))
        print('   mean     %.6f   %+.2f standard errors' % (r['mean'], r['mean_deviation_in_standard_errors']))
        print('   variance %.4f   relative deviation %+.2e, %+.2f standard errors' % (r['variance'], r['variance_relative_deviation'], r['variance_deviation_in_standard_errors']))
    return 0
if __name__ == '__main__':
    sys.exit(main())
