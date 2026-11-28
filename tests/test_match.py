import numpy as np

from face_match.match import eer, identify, verify

def test_verify_threshold():
    a = np.array([1.0, 0.0])
    assert verify(a, np.array([0.9, 0.1]), threshold=0.8)
    assert not verify(a, np.array([0.0, 1.0]), threshold=0.8)

def test_identify_rejects_below_threshold():
    gallery = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert identify(np.array([0.1, 0.9]), gallery, ["a", "b"], 0.999) is None

def test_eer_perfect_scores():
    assert eer([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 0.0
