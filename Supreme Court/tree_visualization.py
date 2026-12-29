# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 01:26:44 2026

@author: dhasa
"""

from sklearn.tree._export import _MPLTreeExporter, _BaseTreeExporter, check_is_fitted, _tree, _criterion
import numpy as np 


class _BaseTreeExporterLabels(_BaseTreeExporter): 
    """ Tree Visualization"""
    def __init__(self, mappings=None, *args, **kwargs): 
        super().__init__(*args, **kwargs)
        self.mappings = mappings
    def node_to_str(self, tree, node_id, criterion): 
        """Generates the node content string"""
        if tree.n_outputs == 1: 
            value = tree.value[node_id][0,:]
        else: 
            value = tree.value[node_id]
        
        labels = (self.label == "root" and node_id == 0) or self.label == "all"
        characters = self.characters 
        node_string = characters[-1]
        
        # Write Node ID 
        if self.node_ids: 
            if labels: 
                node_string += "node "
            node_string += characters[0] + str(node_id) + characters[4]
        
        # Write Decision Criteria
        if tree.children_left[node_id] != _tree.TREE_LEAF: 
            if self.feature_names is not None: 
                feature = self.feature_names[tree.feature[node_id]]
            else: 
                feature = "x%s%s%s" % (
                    characters[1],
                    tree.feature[node_id],
                    characters[2],
                )
            
            score_node = round(tree.threshold[node_id], self.precision)
            if characters[3] == "<=": 
                in_string = ",".join([i for i, j in self.mappings[feature].items() if j <= score_node])
            if characters[3] == "<": 
                in_string = ",".join([i for i, j in self.mappings[feature].items() if j < score_node])
            if characters[3] == ">": 
                in_string = ",".join([i for i, j in self.mappings[feature].items() if j > score_node])
            if characters[3] == ">=": 
                in_string = ",".join([i for i, j in self.mappings[feature].items() if j >= score_node])
                
            node_string += "%s in [%s]\n" % (
                    feature, 
                    in_string
                    # characters[3],
                    # round(tree.threshold[node_id], self.precision),
                    # characters[4],
                )
            
        # Write impurity 
        if self.impurity: 
            if isinstance(criterion, _criterion.FriedmanMSE): 
                criterion = "friedman_mse"
            elif isinstance(criterion, _criterion.MSE) or criterion == "squared_error":
                criterion = "squared_error"
            elif not isinstance(criterion, str): 
                criterion = "impurity"
            if labels: 
                node_string += "%s = " % criterion 
            node_string += (
                str(round(tree.impurity[node_id], self.precision)) + characters[4]
                )
            
        # Write node sample count 
        if labels: 
            node_string += "samples = "
        if self.proportion: 
            percent = (100.0 * tree.n_node_samples[node_id] / float(tree.n_node_samples[0]))
            node_string += str(round(percent, 1)) + "%" + characters[4]
        else: 
            node_string += str(tree.n_node_samples[node_id]) + characters[4]
            
        # Write Distribution/Regression value 
        if self.proportion and tree.n_classes[0] != 1: 
            value = value / tree.weighted_n_node_samples[node_id]
        if labels: 
            node_string += "value = "
        if tree.n_classes[0] == 1: 
            # Regression 
            value_text = np.around(value, self.precision)
        elif self.proportion: 
            # Classification
            value_text = np.around(value, self.precision)
        elif np.all(np.equal(np.mod(value, 1), 0)): 
            # Classification without floating point weights
            value_text = value.astype(int)
        else: 
            # Classification with floating point weights 
            value_text = np.around(value, self.precision)
        
        # Strip Whitespaces 
        value_text = str(value_text.astype("S32")).replace("b'", "'")
        value_text = value_text.replace("' '", ", ").replace("'", "")
        if tree.n_classes[0] == 1 and tree.n_outputs == 1: 
            value_text = value_text.replace("[", "").replace("]", "")
        value_text = value_text.replace("\n", characters[4])
        node_string += value_text + characters[4]
        
        # Write node majority class
        if (
                self.class_names is not None
                and tree.n_classes[0] !=1
                and tree.n_outputs == 1
        ): 
            if labels: 
                node_string += "class = "
            if self.class_names is not True: 
                class_name = self.class_names[np.argmax(value)]
            else: 
                class_name = "y%s%s%s" % (characters[1], np.argmax(value), characters[2])
            node_string += class_name
            
        # Clean new lines 
        if node_string.endswith(characters[4]): 
            node_string = node_string[: -len(characters[4])]
        
        return node_string + characters[5]
    
class _MPLTreeExporterLabel(_MPLTreeExporter, _BaseTreeExporterLabels): 
    def __init__(self, mappings=None, *args, **kwargs): 
        super().__init__(*args, **kwargs)
        self.mappings = mappings
    
    
def plot_treeLabel(
        decision_tree,
        *,
        mappings=None,
        max_depth=None,
        feature_names=None,
        class_names=None,
        label="all",
        filled=False,
        impurity=True,
        node_ids=False,
        proportion=False,
        rounded=False,
        precision=3,
        fontsize=None
        ): 
    
    check_is_fitted(decision_tree)
        
    exporter = _MPLTreeExporterLabel(
        mappings=mappings,
        max_depth=max_depth,
        feature_names=feature_names,
        class_names=class_names,
        label=label,
        filled=filled,
        impurity=impurity,
        node_ids=node_ids,
        proportion=proportion,
        rounded=rounded,
        precision=precision,
        fontsize=fontsize
    )
    return exporter.export(decision_tree)
        
        
        
        
        
        
        
        
        
        
        
        
        