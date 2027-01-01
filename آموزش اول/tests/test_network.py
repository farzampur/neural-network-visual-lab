import numpy as np
from src.data import make_dataset
from src.network import MLP

def test_dataset_shapes_and_labels():
    X,y=make_dataset(50,seed=3)
    assert X.shape==(50,256)
    assert set(np.unique(y)) <= {0,1}

def test_forward_probabilities():
    model=MLP(seed=2)
    p=model.predict_proba(np.zeros((5,256)))
    assert p.shape==(5,)
    assert np.all((p>=0)&(p<=1))

def test_training_reduces_loss():
    X,y=make_dataset(300,seed=4)
    model=MLP(seed=4)
    h=model.train(X,y,epochs=15)
    assert np.isfinite(h["loss"]).all()
    assert len(h["loss"])==15
