import numpy as np
import pandas as pd
from itertools import product
from copy import deepcopy

def perform_mle(network, complete_df: pd.DataFrame, alpha=1.0):
    new_network = deepcopy(network)

    for var_name, var_info in network.items():
        parents = var_info["parents"]
        var_values_indices = list(range(len(var_info["values"])))
        num_var_values = len(var_values_indices)

        # Initialize probability dict for the variable
        new_network[var_name]["probabilities"] = {}

        # Case 1: No parents
        if not parents:
            counts = complete_df[var_name].value_counts().reindex(var_values_indices, fill_value=0)
            total_count = counts.sum()

            # Apply Dirichlet smoothing
            smoothed_counts = counts + alpha
            smoothed_total = total_count + alpha * num_var_values
            probs = (smoothed_counts / smoothed_total).tolist()

            new_network[var_name]["probabilities"]["()"] = probs
            continue

        # Case 2: Has parents
        parent_value_indices = [list(range(len(network[p]["values"]))) for p in parents]
        all_parent_combos = list(product(*parent_value_indices))

        var_parent_counts = complete_df.groupby(parents + [var_name]).size()
        parent_counts = complete_df.groupby(parents).size()

        for parent_key in all_parent_combos:
            total_count = parent_counts.get(parent_key, 0)
            probs = []

            # Apply smoothing to each value of the variable
            smoothed_total = total_count + alpha * num_var_values

            for var_index in var_values_indices:
                count_key = parent_key + (var_index,)
                count = var_parent_counts.get(count_key, 0)
                smoothed_count = count + alpha
                probs.append(smoothed_count / smoothed_total)

            new_network[var_name]["probabilities"][parent_key] = probs

    print(f"Initial MLE (with Dirichlet smoothing α={alpha}) complete. Returning new network CPTs.")
    return new_network

def _perform_mle(network, complete_df, alpha=1.0):
    for var_name, var_info in network.items():
        parents = var_info["parents"]
        var_values_indices = list(range(len(var_info["values"])))
        num_var_values = len(var_values_indices)

        # Case 1: No parents
        if not parents:
            counts = complete_df[var_name].value_counts().reindex(var_values_indices, fill_value=0)
            total_count = counts.sum()

            # Apply Dirichlet smoothing
            smoothed_counts = counts + alpha
            smoothed_total = total_count + alpha * num_var_values
            probs = (smoothed_counts / smoothed_total).tolist()

            var_info["probabilities"]["()"] = probs
            continue

        # Case 2: Has parents
        parent_value_indices = [list(range(len(network[p]["values"]))) for p in parents]
        all_parent_combos = list(product(*parent_value_indices))

        var_parent_counts = complete_df.groupby(parents + [var_name]).size()
        parent_counts = complete_df.groupby(parents).size()

        for parent_key in all_parent_combos:
            total_count = parent_counts.get(parent_key, 0)
            probs = []

            # Apply smoothing to each value of the variable
            smoothed_total = total_count + alpha * num_var_values

            for var_index in var_values_indices:
                count_key = parent_key + (var_index,)
                count = var_parent_counts.get(count_key, 0)
                smoothed_count = count + alpha
                probs.append(smoothed_count / smoothed_total)

            var_info["probabilities"][parent_key] = probs

    print(f"Initial MLE (with Dirichlet smoothing α={alpha}) complete. Network CPTs are populated.")
    return network

def m_step(data: pd.DataFrame, network: dict, alpha: float = 1.0) -> dict:
    """
    Maximization step for EM:
    - Given a fully filled dataset (from E-step), recompute CPTs with Dirichlet smoothing.
    - Returns a NEW network object, does not modify the original.
    """
    # --- THIS IS THE FIX ---
    # Create a deep copy to avoid modifying the original network in-place
    new_network = deepcopy(network)
    # ----------------------

    # Now, iterate over the NEW network object
    for var_name, node in new_network.items():
        parents = node["parents"]
        value_indices = list(range(len(node["values"])))
        num_values = len(value_indices)

        # Reset probability table for the new network
        new_probs = {}

        if parents:
            parent_value_indices = [list(range(len(new_network[p]["values"]))) for p in parents]
            all_parent_combos = list(product(*parent_value_indices))
            
            var_parent_counts = data.groupby(parents + [var_name]).size()
            parent_counts = data.groupby(parents).size()

            for parent_key in all_parent_combos:
                total_count = parent_counts.get(parent_key, 0)
                probs = []
                
                smoothed_total = total_count + alpha * num_values

                for var_index in value_indices:
                    count_key = parent_key + (var_index,)
                    count = var_parent_counts.get(count_key, 0)
                    smoothed_count = count + alpha
                    probs.append(smoothed_count / smoothed_total)

                new_probs[parent_key] = probs
        
        else:
            # Root node: no parents
            counts = {i: 0 for i in value_indices}
            for val in data[var_name]:
                if val in counts:
                    counts[val] += 1
                    
            total_count = sum(counts.values())
            probs = [(counts[i] + alpha) / (total_count + alpha * num_values) for i in value_indices]
            new_probs["()"] = probs

        # Apply the new CPTs to the new network
        node["probabilities"] = new_probs
        print(new_probs)

    return new_network

def e_step(data: pd.DataFrame, network: dict) -> pd.DataFrame:
    """
    Expectation step for EM:
    - For each record with exactly one missing variable, infer the most probable
      value for the missing variable using the current CPTs.
    - Returns a new DataFrame with missing values filled in probabilistically.
    """
    completed_data = data.copy()

    # Iterate over rows that have at least one NaN
    for idx, row in data[data.isnull().any(axis=1)].iterrows():
        missing_vars = row[row.isna()].index.tolist()
        
        if len(missing_vars) == 0:
            continue

        missing_var = missing_vars[0]
        node = network[missing_var]
        parents = node["parents"]
        
        # --- FIX 1: Get indices, not string values ---
        # values = node["values"] # <-- This was used incorrectly
        value_indices = list(range(len(node["values"])))
        
        probs_dict = node["probabilities"]

        # Get parent values from record
        parent_values = []
        for p in parents:
            parent_values.append(row[p])
            
        parent_key = tuple(parent_values) if parents else "()"

        # Retrieve CPT probabilities for this configuration
        if parent_key not in probs_dict:
            probs = np.ones(len(value_indices)) / len(value_indices)
        else:
            probs = np.array(probs_dict[parent_key], dtype=float)
            if probs.sum() == 0: # Handle all-zero-prob case
                probs = np.ones(len(value_indices)) / len(value_indices)
            else:
                probs = probs / probs.sum()  # normalize for safety

        # --- FIX 2: Sample an *index*, not a string value ---
        sampled_index = np.random.choice(value_indices, p=probs)
        completed_data.at[idx, missing_var] = sampled_index

    return completed_data