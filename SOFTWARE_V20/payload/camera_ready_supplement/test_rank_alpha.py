"""Pre-execution algebra and role/readout tests; no model calls."""
from pathlib import Path
import importlib.util
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import rank_alpha_runner as runner
base, e3, odd = runner.core()


class Algebra(unittest.TestCase):
    def test_five_new_configs(self):
        self.assertEqual(len(runner.CONFIGS[1:]), 5)
        self.assertEqual({(r, a) for _, r, a in runner.CONFIGS[1:]}, {(4,.5),(6,.5),(8,.5),(2,.25),(2,1.)})

    def test_official_label_and_swap(self):
        row = dict(candidate1='yes', candidate2='no', official_answer=1,
                   context=['a','b','c','d'], display=dict(display_candidate_order=[2,1], presented_gold_index=2))
        self.assertEqual(base.candidates(row), ('no','yes',1))
        self.assertEqual(base.receiver(row,False)['gold_display_label'], 'B')
        self.assertEqual(base.receiver(row,True)['gold_display_label'], 'A')

    def test_invalid_label_fails(self):
        row = dict(candidate1='yes', candidate2='no', official_answer=1,
                   context=['a','b','c','d'], display=dict(display_candidate_order=[2,1], presented_gold_index=1))
        with self.assertRaises(RuntimeError):
            base.candidates(row)

    def test_alpha_is_only_injection_scale(self):
        vector = np.array([3.,4.],dtype=np.float32)
        for alpha in (.25,.5,1.):
            base.PATCH_FRACTION = alpha
            patch,raw,scale,complete_norm,patch_norm = base.inject_complete(vector,5.,5.,1.)
            np.testing.assert_array_equal(patch,vector*alpha)
            self.assertAlmostEqual(complete_norm,5.)
            self.assertAlmostEqual(patch_norm,alpha*5.)
        base.PATCH_FRACTION = .5

    def test_bad_norm_fails(self):
        with self.assertRaises(RuntimeError):
            base.inject_complete(np.array([3.,4.]),6.,5.,1.)

    def test_all_ranks_roundtrip_oddness_and_norm(self):
        rng = np.random.default_rng(83)
        models = ('a','b','c')
        shared = rng.normal(size=(40,12))
        views = {f'{depth}__{model}':shared @ rng.normal(size=(12,18))+.1*rng.normal(size=(40,18))
                 for model in models for depth in ('T1','T2')}
        for rank in (2,4,6,8):
            state = e3.fit_fixed_rank_gcca(views,e3.AlignmentConfig(shared_rank=rank))
            state = e3.state_from_arrays(e3.state_to_arrays(state))
            x = views['T2__a'][:3]
            mapped = odd.mapped_antisymmetric_odd(state,'a','b',x,3.)
            reverse = odd.mapped_antisymmetric_odd(state,'a','b',-x,3.)
            np.testing.assert_array_equal(reverse,-mapped)
            np.testing.assert_allclose(np.linalg.norm(mapped,axis=1),3.,rtol=1e-6)

    def test_native_gold_margin_sign(self):
        audit = dict(hook_fire_count={'A':1,'B':1},hook_activation_change={'A':1.,'B':1.},
                     prompt_token_ids_sha256='p',candidate_token_ids_sha256={'A':'a','B':'b'},physical_model_forwards=2)
        self.assertEqual(base.arm_record({'A':-1.,'B':-3.},audit,'A',1.,1.,1.)['gold_candidate_margin'],2.)
        self.assertEqual(base.arm_record({'A':-1.,'B':-3.},audit,'B',1.,1.,1.)['gold_candidate_margin'],-2.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
