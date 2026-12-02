import numpy as np
import torch
from torch import nn
from eval.temporal_order import forward, pair_key, permutation
from models.build import VideoClassifier
from models.temporal_shift import CausalShift


def test_permutation_stable_nonidentity_and_independent():
    for seed in range(1729,1739):
        p = permutation('p6_serve_s1',8,seed)
        assert np.array_equal(p,permutation('p6_serve_s1',8,seed))
        assert sorted(p)==list(range(8))
        assert not np.array_equal(p,np.arange(8))
    assert not np.array_equal(permutation('a',8,1729),permutation('b',8,1729))


def test_no_shift_consensus_and_repeated_single():
    torch.manual_seed(8)
    model = VideoClassifier(nn.Sequential(nn.Conv2d(3,5,1),nn.BatchNorm2d(5),
        nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.8)),8)
    x = torch.randn(2,8,3,12,12)
    frames = forward(model,x)
    torch.testing.assert_close(frames.mean(1),forward(model,x.flip(1)).mean(1))
    torch.testing.assert_close(frames.mean(1),forward(model,x[:,permutation('a',8,1729)]).mean(1))
    for i in range(8):
        repeated = x[:,i:i+1].expand(-1,8,-1,-1,-1)
        torch.testing.assert_close(forward(model,repeated).mean(1),forward(model,x[:,i:i+1]).squeeze(1))


def test_clip_isolation_clears_poisoned_stream_cache():
    shift = CausalShift(nn.Identity(),8,2)
    model = VideoClassifier(nn.Sequential(shift,nn.AdaptiveAvgPool2d(1),nn.Flatten()),8)
    x = torch.randn(2,8,4,3,3)
    expected = forward(model,x)
    shift.mode='stream'; shift.cache=torch.full((1,2,3,3),999.)
    torch.testing.assert_close(forward(model,x),expected)
    assert shift.cache is None and shift.mode=='clip'
    torch.testing.assert_close(forward(model,x[:1]),expected[:1])


def test_pairing_rejects_recipe_or_initialization_changes():
    import copy
    a = dict(name='plain',model=dict(shift='none',pretrained='imagenet'),data=dict(frames_root='a',fold=0),seed=0,train=dict(lr=.1))
    b = copy.deepcopy(a); b['name']='tsm'; b['model']['shift']='causal'
    assert pair_key(a,'commit')==pair_key(b,'commit')
    b['model']['pretrained']='kinetics_tsm'
    assert pair_key(a,'commit')!=pair_key(b,'commit')
    b=copy.deepcopy(a); b['train']['lr']=.2
    assert pair_key(a,'commit')!=pair_key(b,'commit')
