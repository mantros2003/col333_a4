import re
import sys
from pprint import pprint
import csv
import copy
import numpy as np
import pandas as pd
from learn import perform_mle, e_step, m_step
from parse_data import parse_bif, parse_data
from bayesian_network import *
from learning_functions import *

def compute_network_diff(net_old, net_new):
    """Compute maximum absolute change across all CPT entries."""
    max_diff = 0.0
    for var in net_old:
        for key in net_old[var]["probabilities"]:
            old_probs = np.array(net_old[var]["probabilities"][key])
            new_probs = np.array(net_new[var]["probabilities"].get(key, old_probs))
            diff = np.max(np.abs(old_probs - new_probs))
            max_diff = max(max_diff, diff)
    return max_diff

# def compute_log_likelihood(df, network):
#     """Compute total log-likelihood of the observed data given the network."""
#     total_ll = 0.0
    
#     for _, row in df.iterrows():
#         row_log_prob = 0.0
        
#         for var, var_info in network.items():
#             val = row[var]
            
#             # Skip missing values (variable is unobserved)
#             if pd.isna(val):
#                 continue

#             parents = var_info["parents"]
            
#             # Skip if parents are missing (can't determine CPT entry)
#             if any(pd.isna(row[p]) for p in parents):
#                 continue 

#             parent_key = tuple(row[p] for p in parents) if parents else "()"
            
#             # Convert value to integer index
#             try:
#                 idx = int(val)
#             except ValueError:
#                 # This case should not happen if parse_data is correct
#                 continue

#             probs = var_info["probabilities"].get(parent_key)
            
#             prob_for_val = 0.0
#             if probs is not None and idx < len(probs) and probs[idx] >= 0:
#                 prob_for_val = probs[idx]
            
#             # --- FIX: Add log-probability instead of multiplying prob ---
#             if prob_for_val > 0:
#                 row_log_prob += np.log(prob_for_val)
#             else:
#                 # This row has zero probability under the model.
#                 # Its log-likelihood is -infinity.
#                 row_log_prob = -np.inf
#                 break # No need to check other variables for this row
        
#         # Add the log-likelihood of this row to the total
#         total_ll += row_log_prob
            
#     return total_ll


# def train_em(network, df, max_iters=100, tol=1e-4, alpha=1.0, verbose=True):
#     complete_df = df.dropna()
#     if not complete_df.empty:
#         network = perform_mle(network, complete_df, alpha=alpha)
#     else:
#         if verbose:
#             print("No complete data — using uniform priors for initialization.")

#     log_likelihoods = []

#     for iteration in range(max_iters):
#         if verbose:
#             print(f"\n=== EM Iteration {iteration+1} ===")

#         df_filled = e_step(df, network)

#         new_network = m_step(df_filled, network, alpha=alpha)

#         log_likelihood = compute_log_likelihood(df, new_network)
#         log_likelihoods.append(log_likelihood)

#         if verbose:
#             print(f"Log-likelihood: {log_likelihood:.6f}")

#         delta = compute_network_diff(network, new_network)
#         if verbose:
#             print(f"Parameter change: {delta:.6e}")

#         network = new_network

#         if delta < tol:
#             if verbose:
#                 print(f"\nConverged after {iteration+1} iterations (Δ={delta:.3e})")
#             break
    

#     if verbose:
#         for v in network:
#             print(v)
#             p = network[v]["probabilities"]
#             for _p in p:
#                 print('\t', _p, p[_p])

#     return network, log_likelihoods


def main(network_file, data_file):
    network = parse_bif(network_file)
    print(f"Parsed {len(network)} variables.\n")
    
    data = parse_data(data_file, network)

    bayesian_net = BayesianNetwork.from_bif_dict(network)
    trainer = EMLearner(bayesian_net, data)
    trainer.fit(max_iter=100, convergence_threshold=1e-6)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python starter.py <hailfinder.bif>")
        sys.exit(1)
    
    main(sys.argv[1], "starter/records.dat")