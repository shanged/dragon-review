"""Local model explanations. No labels, future events, or causal interpretation."""

import numpy as np


def forest_path_effects(model,x,columns,target):
    """Average class-probability changes along each tree's actual decision path.

    Root expectation + feature contributions telescopes to the forest probability.
    Credit depends on split order and correlated features; this is not SHAP.
    """
    class_index=list(model.classes_).index(target)
    x=np.asarray(x,dtype=np.float32)
    effects=np.zeros(len(columns));base=0.0
    for estimator in model.estimators_:
        tree=estimator.tree_;node=0
        def probability(n):
            values=tree.value[n][0]
            return float(values[class_index]/values.sum())
        base+=probability(0)
        while tree.children_left[node]!=tree.children_right[node]:
            feature=tree.feature[node]
            child=tree.children_left[node] if x[feature]<=tree.threshold[node] else tree.children_right[node]
            effects[feature]+=probability(child)-probability(node)
            node=child
    base/=len(model.estimators_);effects/=len(model.estimators_)
    actual=float(model.predict_proba(x.reshape(1,-1))[0,class_index])
    if not np.isclose(base+effects.sum(),actual,atol=1e-9):raise ValueError("Tree explanation failed probability reconstruction")
    return {"method":"tree_path","additive":True,"target":str(target),"probability":actual,"baseline":base,
            "effects":dict(zip(columns,effects.tolist())),
            "description":"Positive pushes toward this outcome; negative pushes away. Credit depends on split order and related inputs can share influence. This explains the model, not causation."}


def replacement_sensitivity(model,x,columns,target,reference):
    x=np.asarray(x,dtype=float);reference=np.asarray(reference,dtype=float)
    if x.shape!=reference.shape:raise ValueError("Reference must match model inputs")
    variants=np.tile(x,(len(columns)+1,1))
    for i in range(len(columns)):variants[i+1,i]=reference[i]
    probabilities=model.predict_proba(variants)[:,list(model.classes_).index(target)]
    return {"method":"median_replacement","additive":False,"target":str(target),"probability":float(probabilities[0]),"baseline":None,
            "effects":dict(zip(columns,(probabilities[0]-probabilities[1:]).tolist())),
            "description":"Sensitivity: current probability minus probability after replacing one input with its training median. Other inputs held fixed; effects do not add up and may form unrealistic combinations. Not causal."}


def explain_model(model,x,columns,target,reference=None):
    from sklearn.ensemble import RandomForestClassifier
    if isinstance(model,RandomForestClassifier):return forest_path_effects(model,x,columns,target)
    if reference is None:raise ValueError("Training-only median reference required for this model")
    return replacement_sensitivity(model,x,columns,target,reference)
