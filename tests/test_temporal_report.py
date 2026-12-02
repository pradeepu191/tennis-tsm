import numpy as np
from scripts.report_temporal_order import scores


def test_scores_average_replicate_metrics_without_ensembling():
    # One perfect replicate and one predicting class zero for every example.
    cm=np.array([[[[2,0],[0,2]],[[2,0],[2,0]]]],dtype=float)
    actual=scores(cm)
    np.testing.assert_allclose(actual['accuracy'],[.75])
    np.testing.assert_allclose(actual['macro_f1'],[(1+1/3)/2])


def test_subject_resampling_keeps_all_clips_in_sampled_subjects():
    cm=np.array([[[[2,1],[0,1]],[[0,1],[1,2]]]],dtype=float)
    weights=np.array([[2,0],[0,2],[1,1]])
    draws=scores(np.einsum('bs,rskl->brkl',weights,cm))
    np.testing.assert_allclose(draws['accuracy'],[.75,.5,.625])
