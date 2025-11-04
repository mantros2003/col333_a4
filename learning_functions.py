import numpy as np
import pandas as pd
import random
import itertools
from bayesian_network import *

def init_mle(data: pd.DataFrame, net: BayesianNetwork, alpha: float = 1.0) -> Dict:
    data = data.dropna()

    cpt = {}

    for node in net.nodes:
        parents = net.nodes[node].parents
        num_vals = len(net.nodes[node].values)
        if not parents:
            val_cnts = data[node].value_counts()

            probs = {(): {}}
            for val in net.nodes[node].values:
                probs[()][val] = (val_cnts.get(val, 0) + alpha) / (len(data) + alpha * num_vals)
            
        else:
            parent_combinations = itertools.product(*[p.values for p in parents])
            probs = {}

            parent_counts = data.groupby([p.name for p in parents]).size()
            parent_var_counts = data.groupby([p.name for p in parents] + [node]).size()
            
            for parent_key in parent_combinations:
                smoothed_total = parent_counts.get(parent_key, 0) + alpha * num_vals
                probs[parent_key] = {}

                for val in net.nodes[node].values:
                    smoothed_count = parent_var_counts.get(parent_key + (val, ), 0) + alpha
                    probs[parent_key][val] = smoothed_count / smoothed_total

        net.nodes[node].set_cpt(probs)
        cpt[node] = probs
    
    return cpt



class EMLearner:
    def __init__(self, network: BayesianNetwork, data: pd.DataFrame):
        self.network = network
        self.data = data
        self.nodes_in_order = list(network.nodes.keys())

    def fit(self, max_iter: int = 100, convergence_threshold: float = 1e-4):
        """
        Runs the EM algorithm to learn CPTs from incomplete data.
        """
        # 1. Initialize CPTs with random probabilities
        current_cpts = self._init_mle_cpts(self.data)
        
        print("Starting EM algorithm...")
        for i in range(max_iter):
            # 2. E-Step: Calculate expected counts from data and current CPTs
            print("Iteration", i+1)
            expected_counts = self._e_step()
            
            # 3. M-Step: Update CPTs by normalizing expected counts
            new_cpts = self._m_step(expected_counts)
            
            # 4. Check for convergence
            if self._check_convergence(new_cpts, convergence_threshold):
                print(f"Converged after {i+1} iterations.")
                return new_cpts
            
            for node, cpt in new_cpts.items():
                self.network.get_node(node).set_cpt(cpt)
            
        print(f"Failed to converge after {max_iter} iterations.")
        return current_cpts
    
    def _e_step(self) -> Dict:
        """
        Performs the Expectation (E) step.
        Calculates the expected counts for all CPT entries given the data
        and the current CPT parameters.
        """
        # Create empty count tables, structured just like the CPTs
        expected_counts = self._create_empty_count_tables()
        
        for _, row in self.data.iterrows():
            missing_vars = row[row.isnull()].index.tolist()
            
            if not missing_vars:
                self._add_weighted_counts(expected_counts, row, 1.0)
                
            elif len(missing_vars) == 1:
                missing_var = missing_vars[0]
                
                # Calculate P(missing_var | observed_evidence)
                posterior = self._compute_posterior(missing_var, row)
                
                # Add "soft" (probabilistic) counts
                for value, probability in posterior.items():
                    if probability == 0:
                        continue
                        
                    # Create a "filled-in" row
                    filled_row = row.copy()
                    filled_row[missing_var] = value
                    
                    # Add counts weighted by the posterior probability
                    self._add_weighted_counts(expected_counts, filled_row, probability)
            else:
                # This case is excluded by your constraint, but good to handle
                pass 
                
        return expected_counts

    def _compute_posterior(self, missing_var: str, row: pd.Series) -> Dict[Any, float]:
        """
        Calculates P(missing_var | evidence) using the Markov Blanket.
        This is the core simplification.
        P(U | E) ∝ P(U | Parents(U)) * Π [P(C | Parents(C))]
                                        for C in Children(U)
        """
        node = self.network.get_node(missing_var)
        scores = {}
        
        # Convert row to a dictionary for easier lookup
        # We drop the NaN value for the missing var itself
        evidence = row.dropna().to_dict()
        
        for value in node.values:
            # Temporarily add the value to the evidence for calculation
            evidence[missing_var] = value
            
            # 1. P(U | Parents(U))
            score = self._get_prob_from_cpt(missing_var, evidence)
            
            # 2. Π P(C | Parents(C)) for all children C
            for child in node.children:
                score *= self._get_prob_from_cpt(child.name, evidence)
                
            scores[value] = score
            
        # Normalize the scores to get probabilities
        total_score = sum(scores.values())
        if total_score == 0:
            # This can happen if evidence is impossible given CPTs
            # Return uniform distribution to avoid division by zero
            num_values = len(node.values)
            return {val: 1.0 / num_values for val in node.values}
            
        posterior = {val: score / total_score for val, score in scores.items()}
        return posterior

    def _m_step(self, expected_counts: Dict, alpha: float = 1.0) -> Dict:
        """
        Performs the Maximization (M) step.
        Normalizes the expected counts from the E-step to create new CPTs.
        """
        new_cpts = {}
        for node_name, count_table in expected_counts.items():
            new_cpt_for_node = {}
            node = self.network.get_node(node_name)
            num_values = len(node.values)
            
            for parent_key, value_counts in count_table.items():
                total_count = sum(value_counts.values())
                smoothed_total = total_count + alpha * num_values

                new_probs = {
                    val: (value_counts.get(val, 0) + alpha) / smoothed_total for val in node.values
                }
                
                new_cpt_for_node[parent_key] = new_probs
            
            #node.set_cpt(new_cpt_for_node)
            new_cpts[node_name] = new_cpt_for_node
            
        return new_cpts
    
    def _get_prob_from_cpt(self, node_name: str, evidence: Dict) -> float:
        """
        Safely gets a probability from a CPT dictionary.
        P(node_name = val | parents = parent_vals)
        """
        node = self.network.get_node(node_name)
        # cpt = cpts[node_name]
        cpt = self.network.nodes[node_name].cpt
        node_value = evidence[node_name]
        
        if not node.parents:
            parent_key = ()
        else:
            parent_key = tuple(evidence[p.name] for p in node.parents)
        
        prob_distribution = cpt.get(parent_key, {})
            
        return prob_distribution.get(node_value, 0.0)
        
    def _add_weighted_counts(self, expected_counts: Dict, row: pd.Series, weight: float):
        for node_name in self.nodes_in_order:
            node = self.network.get_node(node_name)
            value = row[node_name]
            
            if not node.parents:
                parent_key = ()
            else:
                parent_key = tuple(row[p.name] for p in node.parents)

            expected_counts[node_name][parent_key][value] += weight

    def _initialize_random_cpts(self) -> Dict:
        cpts = {}
        for node_name, node in self.network.nodes.items():
            cpt_for_node = {}
            if not node.parents:
                rand_probs = [random.random() for _ in node.values]
                total = sum(rand_probs)
                prob_dict = {val: p / total for val, p in zip(node.values, rand_probs)}
                cpt_for_node[()] = prob_dict
            else:
                parent_value_lists = [p.values for p in node.parents]
                for parent_key in itertools.product(*parent_value_lists):
                    rand_probs = [random.random() for _ in node.values]
                    total = sum(rand_probs)
                    prob_dict = {val: p / total for val, p in zip(node.values, rand_probs)}
                    cpt_for_node[parent_key] = prob_dict
            cpts[node_name] = cpt_for_node
        return cpts
    
    def _init_mle_cpts(self, data: pd.DataFrame, alpha: float = 1.0) -> Dict:
        data = data.dropna()

        cpt = {}

        for node in self.network.nodes:
            parents = self.network.nodes[node].parents
            num_vals = len(self.network.nodes[node].values)
            if not parents:
                val_cnts = data[node].value_counts().to_dict()
                probs = {(): {}}

                for val in self.network.nodes[node].values:
                    probs[()][val] = (val_cnts.get(val, 0) + alpha) / (len(data) + alpha * num_vals)
                
            else:
                parent_combinations = itertools.product(*[p.values for p in parents])
                probs = {}

                parent_counts = data.groupby([p.name for p in parents]).size().to_dict()
                parent_var_counts = data.groupby([p.name for p in parents] + [node]).size().to_dict()
                
                for parent_key in parent_combinations:
                    key = parent_key[0] if len(parents) == 1 else parent_key
                    smoothed_total = parent_counts.get(key, 0) + alpha * num_vals
                    probs[parent_key] = {}
                    # if node == "TempDis":
                    #     print("debug total", key, smoothed_total)

                    for val in self.network.nodes[node].values:
                        var_key = (key, val) if len(parents) == 1 else key + (val,)
                        smoothed_count = parent_var_counts.get(var_key, 0) + alpha
                        probs[parent_key][val] = smoothed_count / smoothed_total
                        # if node == "TempDis":
                        #     print("debug count", key, smoothed_count)

            self.network.get_node(node).set_cpt(probs)
            cpt[node] = probs
        
        return cpt
        
    def _create_empty_count_tables(self) -> Dict:
        """
        Creates a nested dictionary structure to hold counts,
        mirroring the CPTs but initialized to 0.0.
        """
        counts = {}
        for node_name, node in self.network.nodes.items():
            count_table = {}
            if not node.parents:
                # Root node
                count_table[()] = {val: 0.0 for val in node.values}
            else:
                # Child node
                parent_value_lists = [p.values for p in node.parents]
                for parent_key in itertools.product(*parent_value_lists):
                    count_table[parent_key] = {val: 0.0 for val in node.values}
            counts[node_name] = count_table
        return counts

    def _check_convergence(self, new_cpt: Dict, threshold: float, verbose: bool = True) -> bool:
        """
        Checks if the CPTs have converged by comparing the max absolute
        difference in probabilities.
        """
        max_diff = 0.0
        for node_name in self.network.nodes:
            # print(node_name, self.network.get_node(node_name).cpt)
            for parent_key, prob_dist in self.network.get_node(node_name).cpt.items():
                for value, prob1 in prob_dist.items():
                    prob2 = new_cpt[node_name][parent_key][value]
                    if abs(prob2 - prob1) > max_diff:
                        max_diff = abs(prob2 - prob1)
        
        if verbose:
            print(f"Maximum difference: {max_diff:.6f}")
        
        return max_diff < threshold