import re
import csv
import pandas as pd
import numpy as np
import sys
from Node import *

def parse_bif(filename):
    with open(filename, 'r') as f:
        text = f.read()
    
    var_pattern = re.compile(
        r'variable\s+(\w+)\s*\{\s*type\s+discrete\s*\[\s*\d+\s*\]\s*=\s*\{\s*([^\}]+)\s*\}\s*;',
        re.MULTILINE
    )

    variables = {}
    for name, values_str in var_pattern.findall(text):
        values = [v.strip() for v in re.split(r'[,\s]+', values_str) if v.strip()]
        variables[name] = {
            "values": values,
            "parents": [],
            "probabilities": {}
        }
    prob_pattern = re.compile(
        r'probability\s*\(\s*([^\|\)]+?)\s*(?:\|\s*([^\)]+))?\s*\)\s*\{(.*?)\};',
        re.DOTALL | re.MULTILINE
    )

    for target, parents_str, body in prob_pattern.findall(text):
        target = target.strip()
        parents = [p.strip() for p in parents_str.split(',')] if parents_str else []

        if target not in variables:
            variables[target] = {"values": [], "parents": parents, "probabilities": {}}
        else:
            variables[target]["parents"] = parents

        # Clean body
        body = body.strip()
        if body.startswith("table"):
            # Simple unconditional case
            table_vals = re.findall(r'[-\d\.]+', body)
            probs = [float(v) if v != '-1' else -1 for v in table_vals]
            variables[target]["probabilities"]["()"] = probs
        else:
            # Conditional block with multiple parent value rows
            row_pattern = re.compile(r'\(([^\)]+)\)\s*([^\n;]+)')
            for parent_vals, probs_str in row_pattern.findall(body):
                key = tuple(v.strip() for v in parent_vals.split(','))
                probs = [float(x) if x != '-1' else -1 for x in re.findall(r'[-\d\.]+', probs_str)]
                variables[target]["probabilities"][key] = probs

    return variables

def _parse_bif(filename):
    bayes_net = BayesianNetwork()

    with open(filename, 'r') as f:
        text = f.read()
    
    var_pattern = re.compile(
        r'variable\s+(\w+)\s*\{\s*type\s+discrete\s*\[\s*\d+\s*\]\s*=\s*\{\s*([^\}]+)\s*\}\s*;',
        re.MULTILINE
    )

    for name, values_str in var_pattern.findall(text):
        values = [v.strip() for v in re.split(r'[,\s]+', values_str) if v.strip()]
        bayes_net.add_node(name, values)

    prob_pattern = re.compile(
        r'probability\s*\(\s*([^\|\)]+?)\s*(?:\|\s*([^\)]+))?\s*\)\s*\{(.*?)\};',
        re.DOTALL | re.MULTILINE
    )

    for target, parents_str, body in prob_pattern.findall(text):
        target = target.strip()
        parents = [p.strip() for p in parents_str.split(',')] if parents_str else []

        bayes_net.nodes[target].parents = parents

        body = body.strip()
        if body.startswith("table"):
            # Simple unconditional case
            table_vals = re.findall(r'[-\d\.]+', body)
            probs = [float(v) if v != '-1' else -1 for v in table_vals]
            bayes_net.nodes[target].cpt[()] = probs
        else:
            row_pattern = re.compile(r'\(([^\)]+)\)\s*([^\n;]+)')
            for parent_vals, probs_str in row_pattern.findall(body):
                key = tuple(v.strip() for v in parent_vals.split(','))
                probs = [float(x) if x != '-1' else -1 for x in re.findall(r'[-\d\.]+', probs_str)]
                bayes_net.nodes[target].cpt[key] = probs

    return bayes_net

def write_bif(network_dict, filename):
    with open(filename, 'w') as f:
        f.write("network \"unknown\" {\n}\n\n")

        for var_name, var_data in network_dict.items():
            f.write(f"variable {var_name} {{\n")
            
            values = var_data.get('values', [])
            num_values = len(values)
            # Format values as a comma-separated string
            values_str = ", ".join(values)
            
            f.write(f"  type discrete [ {num_values} ] = {{ {values_str} }};\n")
            f.write("}\n\n")

        # --- Write all probability definitions ---
        for var_name, var_data in network_dict.items():
            parents = var_data.get('parents', [])
            
            # Write the probability header
            if not parents:
                # No parents (root node)
                f.write(f"probability ( {var_name} ) {{\n")
            else:
                # With parents (conditional node)
                parents_str = ", ".join(parents)
                f.write(f"probability ( {var_name} | {parents_str} ) {{\n")
            
            # Write the CPT (Conditional Probability Table) body
            probabilities = var_data.get('probabilities', {})
            
            if not parents:
                # Root node: uses 'table' format
                # The parser uses '()' as the key for this case
                probs = probabilities.get('()', [])
                probs_str = " ".join(map(str, probs))
                f.write(f"  table {probs_str};\n")
            else:
                # Conditional node: uses (parent, val, list) format
                # We sort the items (by parent value tuples) to ensure
                # a deterministic and readable output file.
                try:
                    sorted_probs = sorted(probabilities.items())
                except TypeError:
                    # Handle case where '()' might be mixed with tuples
                    sorted_probs = sorted(
                        (k, v) for k, v in probabilities.items() if isinstance(k, tuple)
                    )

                for parent_vals_tuple, probs in sorted_probs:
                    # Format parent values: ('val1', 'val2') -> "val1, val2"
                    parent_vals_str = ", ".join(parent_vals_tuple)
                    # Format probabilities: [0.1, 0.9] -> "0.1 0.9"
                    probs_str = " ".join(map(str, probs))
                    
                    f.write(f"  ( {parent_vals_str} ) {probs_str};\n")
                    
            f.write("}\n\n")

def parse_data(file_path, network):
    data = pd.read_csv(file_path, header=None, quotechar='"', names=network.keys(), keep_default_na=False, na_values=['?'])

    incomplete_mask = data.isnull().any(axis=1)
        
    complete_data = data[~incomplete_mask]
    incomplete_data = data[incomplete_mask]

    print(len(complete_data), len(incomplete_data))

    return data

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python starter.py <hailfinder.bif>")
        sys.exit(1)

    bif_data = parse_bif(sys.argv[1])
    print(f"Parsed {len(bif_data)} variables.")
    comp_data, inc_data = parse_data("starter/records.dat", bif_data)

    # print(comp_data["N0_7muVerMo"].value_counts())
    # num_vals = list(range(len(bif_data["N0_7muVerMo"]["values"])))
    # print(comp_data["N0_7muVerMo"].value_counts().reindex(num_vals, fill_value=0))