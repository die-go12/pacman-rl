import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS","cpu")

import jax
import jax.numpy as jnp
import numpy as np

from tests.controles import preparar
from ppo import action_branch_diagnostic as diagnostic
from ppo import ppo_pacman as ppo


class ActionBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = ppo.env.reset(jax.random.PRNGKey(9)).replace(step=jnp.int32(100))
        cls.params = diagnostic.frozen.NETWORK.init(jax.random.PRNGKey(3),ppo.env.observe(cls.state),ppo.env.legal_actions(cls.state))
        cls.action = int(jnp.argmax(ppo.env.legal_actions(cls.state)))

    def setUp(self):
        diagnostic._run.clear_cache()
        self.addCleanup(diagnostic._run.clear_cache)

    def fake_step(self,terminal="death"):
        def step(state,action):
            second = state.step>=101
            reward = jnp.where(second,20.,10.)
            died = second & (terminal=="death")
            cut = second & (terminal=="cut")
            key,_ = jax.random.split(state.key)
            following = state.replace(key=key,step=state.step+1,score=state.score+reward.astype(jnp.int32),
                lives=state.lives-died.astype(jnp.int32),level=state.level+(~second).astype(jnp.int32),
                terminated=cut,truncated=cut)
            info = ppo.env.StepInfo(reward=reward,died=died,terminated=cut,truncated=cut,stalled=jnp.bool_(False),
                level_cleared=~second,pellets_eaten=jnp.int32(0),ghosts_eaten=jnp.int32(0))
            return following,info
        return step

    def test_selection_is_predeclared_lower_median_and_masks_illegal_video_choices(self):
        preparar(self)
        rows = [dict(level="1",lives_before="1",pellets_before=str(p),game=str(g),life_index="3")
                for p,g in ((10,3),(2,1),(2,0),(20,4))]
        row,count,fallback = diagnostic.select_failure(rows,1)
        self.assertEqual((int(row["game"]),count,fallback),(1,3,False))
        row,count,fallback = diagnostic.select_failure(rows[-1:],1)
        self.assertTrue(fallback)
        alternative,used = diagnostic.choose_video_alternative([.99,.9,.08,.02],[False,True,True,True],
                                                              [False,True,False,True],1)
        self.assertEqual((alternative,used),(2,False))
        alternative,used = diagnostic.choose_video_alternative([.99,.9,.08,.02],[False,True,True,True],
                                                              [False,True,True,True],1)
        self.assertEqual((alternative,used),(2,True))
        expected = [(9,3),(44,3),(48,3),(27,3),(16,3),(47,3)]
        actual = []
        for seed in (0,1,2):
            with (diagnostic.PRIOR/f"seed{seed}/greedy/deaths.csv").open(newline="") as stream:
                saved = list(csv.DictReader(stream))
            for level in (1,2):
                selected,_,_ = diagnostic.select_failure(saved,level)
                actual.append((int(selected["game"]),int(selected["life_index"])))
        self.assertEqual(actual,expected)

    def test_fixed_first_event_and_paired_future_keys_in_both_regimes(self):
        first_keys,future_keys,policy = diagnostic.paired_keys(2,4)
        again = diagnostic.paired_keys(2,4)
        for x,y in zip((first_keys,future_keys,policy),again):
            np.testing.assert_array_equal(x,y)
        for regime in diagnostic.PROTOCOL["regimes"]:
            result = jax.device_get(diagnostic.replay_branch(self.params,self.state,self.action,2,regime,replicas=4,horizon=1))
            before = self.state if regime=="observed_first" else self.state.replace(key=first_keys[0])
            expected,info = ppo.env.step(before,jnp.int32(self.action))
            np.testing.assert_array_equal(result["trace"]["states"].key[0],before.key)
            self.assertEqual(float(result["outcomes"]["raw_score_gain"][0]),float(info.reward))
            np.testing.assert_array_equal(result["final_states"].pacman[0],expected.pacman)
            self.assertEqual(int(result["outcomes"]["observed_steps"][0]),1)
            if not bool(info.died|info.terminated):
                np.testing.assert_array_equal(result["final_states"].key[0],future_keys[0])

    def test_actual_saved_fatal_event_is_verified_and_mismatched_reward_is_rejected(self):
        preparar(self)
        folder = diagnostic.PRIOR/"seed1/greedy"
        with (folder/"deaths.csv").open(newline="") as stream:
            row,_,_ = diagnostic.select_failure(list(csv.DictReader(stream)),1)
        case = dict(state_npz=str(folder/"compact.npz"),game=int(row["game"]),life_index=int(row["life_index"]))
        state = diagnostic.load_state(case)
        self.assertTrue(diagnostic.verify_first_event(state,int(row["action"]),row)["verified"])
        changed = dict(row,raw_reward=str(float(row["raw_reward"])+1))
        with self.assertRaisesRegex(ValueError,"fatal reward"):
            diagnostic.verify_first_event(state,int(row["action"]),changed)

    def test_discount_life_terminal_and_level_clear_continuation(self):
        with mock.patch.object(ppo.env,"step",side_effect=self.fake_step()):
            result = jax.device_get(diagnostic.run_branch(self.params,self.state,self.action,0,replicas=4,horizon=8))
        self.assertTrue(result["outcomes"]["life_completed"].all())
        np.testing.assert_array_equal(result["outcomes"]["observed_steps"],[2]*4)
        np.testing.assert_array_equal(result["final_states"].lives,[2]*4)
        self.assertTrue(result["outcomes"]["cleared_selected_level"].all())
        np.testing.assert_allclose(result["outcomes"]["restricted_life_return"],[2.98]*4,rtol=1e-6)
        np.testing.assert_array_equal(result["outcomes"]["raw_score_gain"],[30.]*4)

    def test_cuts_and_horizon_are_censored_not_bootstrapped_or_zero_completed(self):
        with mock.patch.object(ppo.env,"step",side_effect=self.fake_step("cut")):
            result = jax.device_get(diagnostic.run_branch(self.params,self.state,self.action,0,replicas=4,horizon=8))
        summary = diagnostic.summarize(result["outcomes"])
        self.assertEqual(summary["environment_cuts"],4)
        self.assertEqual(summary["completed_lives"],0)
        self.assertIsNone(summary["primary_mean_full_life_return"])
        self.assertIsNone(summary["complete_only_mean_life_return"])
        self.assertAlmostEqual(summary["restricted_mean_observed_return"],2.98,places=5)
        diagnostic._run.clear_cache()
        with mock.patch.object(ppo.env,"step",side_effect=self.fake_step("none")):
            result = jax.device_get(diagnostic.run_branch(self.params,self.state,self.action,0,replicas=4,horizon=1))
        self.assertTrue(result["outcomes"]["horizon_censored"].all())
        self.assertIsNone(diagnostic.summarize(result["outcomes"])["primary_mean_full_life_return"])

    def test_replay_keeps_full_batch_rng_but_only_single_relative_trace(self):
        with mock.patch.object(ppo.env,"step",side_effect=self.fake_step()):
            primary = jax.device_get(diagnostic.run_branch(self.params,self.state,self.action,1,replicas=4,horizon=5))
            replay = jax.device_get(diagnostic.replay_branch(self.params,self.state,self.action,1,replicas=4,horizon=5))
        for key,value in primary["outcomes"].items():
            np.testing.assert_array_equal(value,replay["outcomes"][key],err_msg=key)
        self.assertEqual(int(replay["trace"]["length"]),2)
        np.testing.assert_array_equal(replay["trace"]["states"].step[:3],[100,101,102])
        self.assertEqual(replay["trace"]["states"].pellets.shape,(6,31,28))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"replay.npz"
            diagnostic.save_trace(path,replay,dict(case_id="case",state_global_step=100),self.action,"observed_first")
            with np.load(path,allow_pickle=False) as data:
                self.assertEqual(data["states_pellets"].shape,(3,31,28))
                self.assertEqual(data["actions"].shape,(2,))

    def test_paired_differences_use_only_fully_completed_pairs_and_label_conditioning(self):
        chosen = dict(life_completed=np.array([True,True,False,True]),restricted_life_return=np.array([1.,2.,3.,4.]))
        alternative = dict(life_completed=np.array([True,False,True,True]),restricted_life_return=np.array([3.,5.,4.,9.]))
        comparison = diagnostic.paired_comparison(chosen,alternative)
        self.assertEqual(comparison["fully_completed_pairs"],2)
        self.assertTrue(comparison["conditional_on_pair_completion"])
        self.assertEqual(comparison["mean_alternative_minus_chosen"],3.5)
        self.assertAlmostEqual(comparison["paired_monte_carlo_se"],1.5)
        alternative["life_completed"][:] = False
        self.assertIsNone(diagnostic.paired_comparison(chosen,alternative)["mean_alternative_minus_chosen"])

    def test_microbatch_storage_and_legality_guards(self):
        shape = jax.eval_shape(lambda p:diagnostic._run(p,self.state,self.action,0,32,1000,"observed_first",False),self.params)
        self.assertEqual(shape["final_states"].pellets.shape,(32,31,28))
        self.assertEqual(shape["trace"],{})
        self.assertLess(sum(np.prod(x.shape)*np.dtype(x.dtype).itemsize for x in jax.tree.leaves(shape)),100_000)
        illegal = int(np.flatnonzero(~np.asarray(ppo.env.legal_actions(self.state)))[0])
        with self.assertRaisesRegex(ValueError,"Illegal actions"):
            diagnostic.run_branch(self.params,self.state,illegal,0)
        with self.assertRaises(ValueError):
            diagnostic.run_branch(self.params,self.state,self.action,0,replicas=33)

    def test_sources_models_prior_inputs_and_fresh_output_are_pinned(self):
        preparar(self)
        manifest = diagnostic.input_manifest()
        diagnostic.frozen.verify_inputs(manifest)
        changed = dict(manifest["source_sha256"])
        changed["agentes/ppo/action_branch_diagnostic.py"] = "bad"
        with self.assertRaisesRegex(ValueError,"source changed"):
            diagnostic.frozen.verify_inputs(dict(manifest,source_sha256=changed))
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp)/"old"
            marker.write_text("keep")
            with self.assertRaises(FileExistsError):
                diagnostic.run_diagnostic(Path(temp))
            self.assertEqual(marker.read_text(),"keep")


if __name__=="__main__":
    unittest.main()
