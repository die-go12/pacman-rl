import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS","cpu")

import distrax
import jax
import jax.numpy as jnp
import numpy as np

from tests.controles import preparar
from ppo import level_progress_diagnostic as diagnostic
from ppo import ppo_pacman as ppo


class LevelProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = ppo.env.reset(jax.random.PRNGKey(0))
        cls.params = diagnostic.frozen.NETWORK.init(jax.random.PRNGKey(7),ppo.env.observe(state),ppo.env.legal_actions(state))

    def history(self,rewards,died,cut=None,levels=None,valid=None,values=None):
        reward = np.asarray(rewards,np.float32).reshape(-1,1)
        shape = reward.shape
        return dict(raw_reward=reward,died=np.asarray(died,bool).reshape(shape),
            cut=np.zeros(shape,bool) if cut is None else np.asarray(cut,bool).reshape(shape),
            valid=np.ones(shape,bool) if valid is None else np.asarray(valid,bool).reshape(shape),
            level=np.ones(shape,np.uint8) if levels is None else np.asarray(levels,np.uint8).reshape(shape),
            value=np.zeros(shape,np.float32) if values is None else np.asarray(values,np.float32).reshape(shape))

    def test_actual_original_evaluator_matches_every_field_greedy_and_stochastic(self):
        for greedy in (True,False):
            result = diagnostic.evaluate_levels(self.params,episodes=4,max_steps=24,greedy=greedy)
            reference = ppo.evaluar_detallado(self.params,jax.random.PRNGKey(1000),4,greedy=greedy,max_pasos=24)
            for name,values in reference.items():
                np.testing.assert_array_equal(result["metrics"][name],values,err_msg=name)
            self.assertEqual(int(result["history"]["valid"].sum()),int(np.asarray(reference["pasos"]).sum()))
            self.assertEqual(int(result["exposure"]["exposure_steps"].sum()),int(np.asarray(reference["pasos"]).sum()))

    def test_scalar_history_and_fixed_event_states_stay_bounded(self):
        shape = jax.eval_shape(lambda p:diagnostic._evaluate(p,1000,64,10000,True),self.params)
        history_bytes = sum(np.prod(x.shape)*np.dtype(x.dtype).itemsize for x in shape["history"].values())
        self.assertEqual(history_bytes,7_680_000)
        self.assertLess(history_bytes+10000*64*5,20_000_000)
        self.assertEqual(shape["death_prestates"].pellets.shape,(64,3,31,28))
        self.assertEqual(shape["entry_states"][0].pellets.shape,(64,31,28))
        self.assertEqual(shape["history"]["level"].dtype,np.dtype("uint8"))

    def test_life_mc_excludes_censored_tail_but_preserves_completed_previous_life(self):
        history = self.history([10,20,30,40],[False,True,False,False],cut=[False,False,False,True])
        returns,included = diagnostic.life_mc_returns(history)
        np.testing.assert_array_equal(included[:,0],[True,True,False,False])
        np.testing.assert_allclose(returns[:2,0],[2.98,2.])
        self.assertTrue(np.isnan(returns[2:,0]).all())
        history["cut"][:] = False
        capped,capped_mask = diagnostic.life_mc_returns(history)
        np.testing.assert_array_equal(capped_mask,included)
        np.testing.assert_allclose(capped,returns,equal_nan=True)

    def test_mc_level_clear_is_not_terminal_and_death_wins_over_cut(self):
        history = self.history([10,20],[False,True],cut=[False,True],levels=[1,2])
        returns,included = diagnostic.life_mc_returns(history)
        self.assertTrue(included.all())
        np.testing.assert_allclose(returns[:,0],[2.98,2.])
        history["valid"][1] = False
        _,included = diagnostic.life_mc_returns(history)
        self.assertFalse(included.any())

    def test_calibration_statistics_sample_counts_constant_variance_and_behavior_labels(self):
        history = self.history([0,0,0],[False,False,True],values=[2,3,4])
        target = np.array([[1],[3],[5]],np.float32)
        included = np.ones_like(target,bool)
        row = diagnostic.calibration_rows(history,target,included,False)[0]
        self.assertEqual(row["included_samples"],3)
        self.assertEqual(row["behavior_label"],"on_policy_stochastic")
        self.assertAlmostEqual(row["bias"],0.)
        self.assertAlmostEqual(row["mae"],2/3)
        self.assertAlmostEqual(row["rmse"],np.sqrt(2/3))
        self.assertAlmostEqual(row["explained_variance"],.75)
        constant = diagnostic.calibration_rows(history,np.ones_like(target),included,True)[0]
        self.assertIsNone(constant["explained_variance"])
        self.assertEqual(constant["behavior_label"],"behavior_mismatch_greedy")
        self.assertTrue(constant["value_is_not_q"])
        masked = diagnostic.calibration_rows(history,target,np.zeros_like(included),False)[0]
        self.assertEqual(masked["censored_samples"],3)
        self.assertIsNone(masked["bias"])

    def test_conditional_level2_coverage_strata_and_heatmap_never_mix_next_board(self):
        states = jax.vmap(ppo.env.reset)(diagnostic.frozen.evaluation_keys(1000,4))
        pellets = jnp.zeros_like(states.pellets).at[0,1,1].set(1).at[1,2,2].set(1).at[2,3,3].set(1)
        states = states.replace(level=jnp.array([1,2,3,2]),pellets=pellets,pellets_left=jnp.array([1,100,244,20]))
        entries = dict(step=np.array([[-1,-1],[100,-1],[100,400],[100,-1]]),
                       lives=np.array([[-1,-1],[1,-1],[3,2],[2,-1]]))
        exposure = dict(exposure_steps=np.zeros((4,4),int))
        exposure["exposure_steps"][2] = [0,40,100,200]
        summary,heatmap = diagnostic.level2_summary(states,entries,exposure)
        self.assertEqual(summary["entered_games"],3)
        self.assertEqual(summary["completed_level2_games"],1)
        self.assertEqual(summary["heatmap_games"],2)
        self.assertEqual(int(heatmap[1,1]),0)
        self.assertEqual(int(heatmap[2,2]),1)
        self.assertEqual(int(heatmap[3,3]),0)
        self.assertEqual(summary["per_game"][2]["coverage_percent"],100.)
        self.assertEqual(summary["per_game"][2]["remaining_pellets"],0)
        self.assertEqual(summary["by_entry_lives"][2]["completed_level2_games"],1)
        self.assertEqual(summary["by_entry_lives"][0]["level2_steps_mean"],40.)

    def test_actual_entry_power_refill_and_death_are_attributed_to_correct_level(self):
        reset = ppo.env.reset
        class FixedNetwork:
            def apply(self,params,observation,legal):
                return distrax.Categorical(logits=jnp.where(legal,-jnp.arange(4,dtype=jnp.float32),-1e9)),jnp.float32(0)
        def staged_reset(key):
            state = reset(key)
            action = jnp.argmax(ppo.env.legal_actions(state)).astype(jnp.int32)
            target = jnp.asarray(ppo.env.maze.NEIGHBOR_FLAT)[state.pacman[0]*ppo.env.W+state.pacman[1],action]
            return state.replace(pellets=jnp.zeros_like(state.pellets).at[target//ppo.env.W,target%ppo.env.W].set(2),
                                 pellets_left=jnp.int32(1))
        with mock.patch.object(diagnostic.frozen,"NETWORK",FixedNetwork()),mock.patch.object(ppo.env,"reset",side_effect=staged_reset):
            result = jax.device_get(diagnostic.evaluate_levels(self.params,episodes=1,max_steps=2))
        self.assertEqual(int(result["entries"]["step"][0,0]),1)
        self.assertEqual(int(result["entries"]["lives"][0,0]),3)
        self.assertEqual(int(result["exposure"]["power_pills_eaten"][1,0]),1)
        self.assertEqual(int(result["exposure"]["pellets_eaten"][1,0]),1)
        self.assertEqual(int(result["entry_states"][0].level[0]),2)
        self.assertEqual(int((result["entry_states"][0].pellets[0]==2).sum()),4)
        def fatal_reset(key):
            state = reset(key)
            neighbor = jnp.asarray(ppo.env.maze.NEIGHBOR_FLAT)[state.pacman[0]*ppo.env.W+state.pacman[1]]
            neighbor = jnp.where(neighbor>=0,neighbor,neighbor.max())
            return state.replace(level=jnp.int32(2),lives=jnp.int32(1),
                ghosts=jnp.stack((neighbor//ppo.env.W,neighbor%ppo.env.W),axis=-1),
                ghost_state=jnp.full(4,ppo.env.GHOST_NORMAL,jnp.int32))
        with mock.patch.object(diagnostic.frozen,"NETWORK",FixedNetwork()),mock.patch.object(ppo.env,"reset",side_effect=fatal_reset):
            death = jax.device_get(diagnostic.evaluate_levels(self.params,episodes=1,max_steps=1))
        self.assertEqual(int(death["exposure"]["life_deaths"][2,0]),1)
        self.assertEqual(int(death["death_records"]["level"][0,2]),2)
        self.assertEqual(int(death["death_records"]["lives_after"][0,2]),0)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)/"mode"
            diagnostic.save_mode(folder,0,"stochastic",death,None)
            self.assertTrue((folder/"calibration.json").is_file())
            self.assertTrue((folder/"counterfactuals.csv").is_file())
            with np.load(folder/"compact.npz",allow_pickle=False) as arrays:
                self.assertEqual(arrays["history_raw_reward"].shape,(1,1))

    def test_fresh_output_manifest_and_cached_per_game_identity_are_enforced(self):
        preparar(self)
        manifest = diagnostic.input_manifest()
        diagnostic.frozen.verify_inputs(manifest)
        source = dict(manifest["source_sha256"])
        source["agentes/ppo/level_progress_diagnostic.py"] = "wrong"
        with self.assertRaisesRegex(ValueError,"source changed"):
            diagnostic.frozen.verify_inputs(dict(manifest,source_sha256=source))
        metrics = dict(puntaje=np.array([1,2]),pasos=np.array([3,4]))
        with self.assertRaisesRegex(ValueError,"per game"):
            diagnostic.frozen.verify_greedy(metrics,dict(partidas=dict(puntaje=[2,1],pasos=[3,4])))
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp)/"keep"
            marker.write_text("old")
            with self.assertRaises(FileExistsError):
                diagnostic.run_diagnostic(Path(temp))
            self.assertEqual(marker.read_text(),"old")

    def test_mismatched_critic_reward_or_discount_is_rejected_before_calibration(self):
        preparar(self)
        original = json.loads((diagnostic.MODELS[0]/"config.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/"evaluations").mkdir()
            (folder/"params.msgpack").write_bytes(b"unused-test-weights")
            (folder/"evaluations"/f"eval_{original['NUM_UPDATES']:06d}.json").write_text("{}")
            for name,value in (("GAMMA",.9),("REWARD_SCALE",1.),("DEATH_PENALTY",10.),("GHOST_REWARD_SCALE",.25)):
                (folder/"config.json").write_text(json.dumps(dict(original,**{name:value})))
                with self.subTest(name=name),mock.patch.object(diagnostic,"MODELS",{0:folder}):
                    with self.assertRaisesRegex(ValueError,"calibration objective changed"):
                        diagnostic.input_manifest()


if __name__=="__main__":
    unittest.main()
