from typing import List, Dict, Any, Tuple, Union

class Node:
    def __init__(self, name: str, values: List[Any]):
        self.name = name
        self.values = values
        self.parents: List['Node'] = []
        self.children: List['Node'] = []
        self.cpt: Dict = {}

    def add_parent(self, parent_node: 'Node'):
        if parent_node not in self.parents:
            self.parents.append(parent_node)

    def add_child(self, child_node: 'Node'):
        if child_node not in self.children:
            self.children.append(child_node)

    def set_cpt(self, cpt_data: Dict[Union[Tuple, Any], Dict[Any, float]]):
        self.cpt = cpt_data
        # for parent_key, probs in cpt_data.items():
        #     if abs(sum(probs.values()) - 1.0) > 1e-3:
        #         print(self.name, parent_key, sum(probs.values()))
        #     for var_val, prob in probs.items():
        #         if prob < 0 or prob > 1:
        #             print(self.name, parent_key, var_val, prob)
        # print(f"CPT for {self.name} set successfully.")

    def get_probability(self, self_value: Any, parent_evidence: Dict[str, Any]) -> float:
        if not self.parents:
            return self.cpt.get(self_value, 0.0)

        # Child node: Build the parent value tuple key from the evidence
        try:
            parent_key = tuple(parent_evidence[p.name] for p in self.parents)
        except KeyError as e:
            raise ValueError(f"Missing evidence for parent: {e.args[0]} of {self.name}")

        # Get the distribution P(Self | parents)
        prob_distribution = self.cpt[parent_key]

        # Get the specific probability P(self_value | parents)
        return prob_distribution.get(self_value, 0.0)

    def __repr__(self) -> str:
        parent_names = [p.name for p in self.parents]
        return f"<Node: {self.name}, Values: {self.values}, Parents: {parent_names}>"
    
class BayesianNetwork:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}

    def add_node(self, name: str, values: List[Any]):
        self.nodes[name] = Node(name, values)

    def add_edge(self, parent_name: str, child_name: str):
        parent_node = self.nodes[parent_name]
        child_node = self.nodes[child_name]
        
        child_node.add_parent(parent_node)
        parent_node.add_child(child_node)

    def set_cpt(self, node_name: str, cpt_data: Dict):
        self.nodes[node_name].set_cpt(cpt_data)

    def get_node(self, name: str) -> Node:
        return self.nodes[name]
    
    @staticmethod
    def from_bif_dict(bif_data: Dict[str, Any]) -> 'BayesianNetwork':
        net = BayesianNetwork()
        
        for node_name, node_info in bif_data.items():
            net.add_node(node_name, node_info["values"])
        
        for node_name, node_info in bif_data.items():
            for parent in node_info["parents"]:
                net.add_edge(parent, node_name)
            
            probs = node_info["probabilities"]
            cpt = {}
            for parent_key, probs in node_info["probabilities"].items():
                if parent_key == "()":
                    # No parents
                    cpt[()] = {
                        val: p for val, p in zip(node_info["values"], probs)
                    }
                else:
                    # Conditional
                    cpt[parent_key] = {
                        val: p for val, p in zip(node_info["values"], probs)
                    }

            net.set_cpt(node_name, cpt)

        return net

    def __repr__(self) -> str:
        return f"<BayesianNetwork with {len(self.nodes)} nodes>"