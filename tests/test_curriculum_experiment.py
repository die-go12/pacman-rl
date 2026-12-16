"""Bounded curriculum contracts; no full pilot is launched."""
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
from ppo import curriculum_experiment as curriculum
from ppo import episodic_life_experiment as episodic
from ppo import ppo_pacman as baseline


class CurriculumTests(unittest.TestCase):
    def assert_tree_bits(self,actual,expected):
        a,b = jax.tree.leaves(actual),jax.tree.leaves(expected)
        self.assertEqual(len(a),len(b))
        for x,y in zip(a,b):
            x,y = np.asarray(x),np.asarray(y)
            self.assertEqual((x.shape,x.dtype),(y.shape,y.dtype))
            self.assertEqual(x.tobytes(),y.tobytes())

    def test_folded_reset_mixes_levels_without_changing_actor_state_or_keys(self):
        keys = jax.random.split(jax.random.PRNGKey(1),128)
        original = jax.vmap(baseline.env.reset)(keys)
        disabled = jax.vmap(lambda k:curriculum.curriculum_reset(baseline.env.reset,k,0.))(keys)
        self.assert_tree_bits(disabled,original)
        level2 = jax.vmap(lambda k:curriculum.curriculum_reset(baseline.env.reset,k,1.))(keys)
        self.assertTrue(np.all(np.asarray(level2.level)==2))
        self.assert_tree_bits(level2.replace(level=original.level),original)
        mixed = jax.vmap(lambda k:curriculum.curriculum_reset(baseline.env.reset,k,.5))(keys)
        repeated = jax.vmap(lambda k:curriculum.curriculum_reset(baseline.env.reset,k,.5))(keys)
        self.assertEqual(set(np.asarray(mixed.level).tolist()),{1,2})
        self.assert_tree_bits(mixed,repeated)
        self.assert_tree_bits(mixed.replace(level=original.level),original)
        self.assertTrue(np.all(np.asarray(mixed.lives)==3))
        self.assertTrue(np.all(np.asarray(mixed.pellets_left)==244))
        self.assertTrue(np.all(np.asarray(mixed.score)==0))
        for probability in (-.1,1.1,float("nan"),float("inf")):
            with self.subTest(probability=probability),self.assertRaises(ValueError):
                curriculum.curriculum_reset(baseline.env.reset,keys[0],probability)

    def test_disabled_mode_is_bitwise_identical_to_old_episodic_life_runner(self):
        old,_ = episodic.isolated_modules(True)
        new,_ = curriculum.isolated_modules(0.)
        config = dict(baseline.CONFIG_BASE,TOTAL_TIMESTEPS=16,NUM_ENVS=2,NUM_STEPS=4,
                      UPDATE_EPOCHS=2,NUM_MINIBATCHES=2,ENT_COEF=.01)
        old_cfg,new_cfg = dict(config),dict(config)
        old_init,old_step = old.make_runner(old_cfg)
        new_init,new_step = new.make_runner(new_cfg)
        with mock.patch.object(baseline.env,"MAX_STEPS",3):
            a = jax.jit(old_init)(jax.random.PRNGKey(1))
            b = jax.jit(new_init)(jax.random.PRNGKey(1))
            a,ma = jax.block_until_ready(jax.jit(lambda s:old_step(s,2))(a))
            b,mb = jax.block_until_ready(jax.jit(lambda s:new_step(s,2))(b))
        self.assertEqual(old_cfg,new_cfg)
        self.assert_tree_bits((a[0].params,a[0].opt_state,a[0].step,a[1],a[2],ma),
                              (b[0].params,b[0].opt_state,b[0].step,b[1],b[2],mb))

    def test_initial_parameters_and_outer_rng_match_even_when_all_starts_level2(self):
        old,_ = episodic.isolated_modules(True)
        new,_ = curriculum.isolated_modules(1.)
        config = dict(baseline.CONFIG_BASE,TOTAL_TIMESTEPS=8,NUM_ENVS=2,NUM_STEPS=2,NUM_MINIBATCHES=1)
        old_init,_ = old.make_runner(dict(config))
        new_init,_ = new.make_runner(dict(config))
        a = jax.jit(old_init)(jax.random.PRNGKey(1))
        b = jax.jit(new_init)(jax.random.PRNGKey(1))
        self.assert_tree_bits((a[0].params,a[0].opt_state,a[2]),(b[0].params,b[0].opt_state,b[2]))
        self.assertTrue(np.all(np.asarray(b[1].level)==2))
        self.assert_tree_bits(a[1],b[1].replace(level=a[1].level))

    def test_nonfinal_death_keeps_existing_board_instead_of_starting_curriculum_again(self):
        core,_ = curriculum.isolated_modules(1.)
        state = core.env.reset(jax.random.PRNGKey(8))
        neighbor = jnp.asarray(baseline.env.maze.NEIGHBOR_FLAT)[state.pacman[0]*baseline.env.W+state.pacman[1]]
        neighbor = jnp.where(neighbor>=0,neighbor,neighbor.max())
        state = state.replace(ghosts=jnp.stack((neighbor//baseline.env.W,neighbor%baseline.env.W),axis=-1),
                              ghost_state=jnp.full(4,baseline.env.GHOST_NORMAL,jnp.int32))
        action = jnp.argmax(baseline.env.legal_actions(state)).astype(jnp.int32)
        following,info = core.env.step(state,action)
        self.assertTrue(bool(info.died))
        self.assertFalse(bool(following.terminated))
        states = jax.tree.map(lambda x:x[None],following)
        infos = jax.tree.map(lambda x:x[None],info)
        reset = core.reset_auto(states,infos,jax.random.PRNGKey(90))
        self.assert_tree_bits(reset,states)
        self.assertEqual(int(reset.lives[0]),2)
        self.assertEqual(int(reset.level[0]),2)

    def test_compact_counters_attribute_prelevel_and_exclude_false_initial_level2_entries(self):
        core,_ = curriculum.isolated_modules(.5)
        states = jax.vmap(baseline.env.reset)(jax.random.split(jax.random.PRNGKey(0),3))
        states = states.replace(level=jnp.array([2,2,3]),step=jnp.array([244,1,99]),
            lives=jnp.array([2,3,0]),terminated=jnp.array([False,False,True]))
        info = baseline.env.StepInfo(reward=jnp.array([10.,0.,0.]),died=jnp.array([False,False,True]),
            terminated=jnp.array([False,False,True]),truncated=jnp.zeros(3,bool),stalled=jnp.zeros(3,bool),
            level_cleared=jnp.array([True,False,False]),pellets_eaten=jnp.array([1,0,0]),ghosts_eaten=jnp.zeros(3,jnp.int32))
        records = core.collect_step_metrics(states,info)
        metrics = core.aggregate_episode_metrics(jax.tree.map(lambda x:x[None],records))
        self.assertEqual([int(metrics[f"train_steps_{s}"]) for s in curriculum.STAGES],[1,1,1])
        self.assertEqual(int(metrics["train_starts_level2"]),1)
        self.assertEqual(int(metrics["train_clears_level1"]),1)
        self.assertEqual(int(metrics["train_natural_entries_level2_lives2"]),1)
        self.assertEqual(sum(int(metrics[f"train_natural_entries_level2_lives{x}"]) for x in (1,2,3)),1)
        self.assertEqual(sum(int(metrics[f"train_deaths_{s}"]) for s in curriculum.STAGES),int(metrics["muertes"]))

    def test_evaluation_uses_original_level1_resets_and_matches_all_per_game_fields(self):
        core,runner = curriculum.isolated_modules(1.)
        self.assertIs(core.evaluar_detallado,baseline.evaluar_detallado)
        state = baseline.env.reset(jax.random.PRNGKey(0))
        params = baseline.ActorCritic(4).init(jax.random.PRNGKey(3),baseline.env.observe(state),baseline.env.legal_actions(state))
        expected = baseline.evaluar_detallado(params,jax.random.PRNGKey(1000),3,max_pasos=4)
        actual = core.evaluar_detallado(params,jax.random.PRNGKey(1000),3,max_pasos=4)
        self.assert_tree_bits(actual,expected)
        config = dict(baseline.CONFIG_BASE,NUM_ENVS=2,NUM_STEPS=2,EVAL_EPISODES=3,EVAL_MAX_PASOS=4,EVAL_SEED=1000)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"eval.json"
            row = runner.save_evaluation(path,params,config,1,0.)
            document = curriculum.read_json(path)
            self.assertEqual(document["curriculum_diagnostic"]["evaluation_start_level"],1)
            self.assertEqual(row["level3_games"],0)
            self.assertEqual(row["level2_entries_with_2plus_lives"],0)
            for key,value in expected.items():
                np.testing.assert_array_equal(document["partidas"][key],value)

    def test_plan_pins_old_pilot_and_baseline_arrival_lives_without_other_hyperparameter_changes(self):
        preparar(self)
        plan = curriculum.build_plan(curriculum.CONTROL)
        old = curriculum.read_json(curriculum.CONTROL/"config.json")
        self.assertEqual({k:plan["config"][k] for k in old},old)
        self.assertEqual(set(plan["config"])-set(old),{"CURRICULUM_LEVEL2_PROBABILITY","CURRICULUM_ADAPTER_SHA256"})
        self.assertEqual(plan["config"]["CURRICULUM_LEVEL2_PROBABILITY"],.5)
        self.assertEqual(plan["config"]["SEED"],1)
        self.assertEqual(plan["config"]["NUM_UPDATES"]*8*128,9_994_240)
        self.assertEqual(plan["baseline_final_level2_entries_with_2plus_lives"],7)
        self.assertEqual(plan["baseline_intermediate_entry_lives"],"unknown_not_logged")

    def test_fresh_guard_locks_and_source_pin_refuse_unsafe_resume(self):
        preparar(self)
        core,runner = curriculum.isolated_modules()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"experiment"
            with mock.patch.object(curriculum,"isolated_modules",return_value=(core,runner)),mock.patch.object(curriculum,"export_reports",return_value={}),mock.patch.object(runner,"run_experiment",side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    curriculum.run_experiment(path, control_dir=curriculum.CONTROL)
            plan = curriculum.read_json(path/"plan.json")
            curriculum.verify_plan(path,plan)
            with self.assertRaises(FileExistsError):
                curriculum.run_experiment(path, control_dir=curriculum.CONTROL)
            with curriculum.exclusive_lock(path/"process.lock"):
                with self.assertRaisesRegex(ValueError,"duplicate work"):
                    curriculum.run_experiment(path, resume=True, control_dir=curriculum.CONTROL)
            snapshot = path/"sources/agentes/ppo/curriculum_experiment.py"
            snapshot.write_bytes(snapshot.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"source copy changed"):
                curriculum.run_experiment(path, resume=True, control_dir=curriculum.CONTROL)

    def test_real_checkpoint_resume_preserves_mix_state_rng_metrics_and_normal_eval(self):
        core,runner = curriculum.isolated_modules(.5)
        config = dict(baseline.CONFIG_BASE,TOTAL_TIMESTEPS=8,NUM_ENVS=2,NUM_STEPS=2,
            UPDATE_EPOCHS=1,NUM_MINIBATCHES=1,ENT_COEF=.01,SEED=1,EVAL_SEED=1000,
            EVAL_EPISODES=2,EVAL_MAX_PASOS=4,EPISODIC_LIFE_TARGETS=True,CURRICULUM_LEVEL2_PROBABILITY=.5)
        cfg,initialize,advance = runner.prepare_runner(config,1)
        template = jax.jit(initialize)(jax.random.PRNGKey(1))
        expected,metrics = jax.block_until_ready(jax.jit(lambda s:advance(s,2))(template))
        for number in range(2):
            self.assertEqual(sum(int(metrics[f"train_steps_{stage}"][number]) for stage in curriculum.STAGES),4)
            self.assertEqual(sum(int(metrics[f"train_deaths_{stage}"][number]) for stage in curriculum.STAGES),int(metrics["muertes"][number]))
        self.assertEqual(int(metrics["train_starts_level1"].sum()+metrics["train_starts_level2"].sum()),2)
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)/"run"
            with mock.patch.object(runner,"save_evaluation",side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_experiment(run,config,updates_per_checkpoint=1)
            first = run/"checkpoints/checkpoint_000001.msgpack"
            original = curriculum.digest(first)
            runner.run_experiment(run,config,resume=True,updates_per_checkpoint=1)
            self.assertEqual(curriculum.digest(first),original)
            actual,_ = runner.load_checkpoint(run/"checkpoints/checkpoint_000002.msgpack",template,cfg,2)
            self.assert_tree_bits((actual[0].params,actual[0].opt_state,actual[0].step,actual[1],actual[2]),
                                  (expected[0].params,expected[0].opt_state,expected[0].step,expected[1],expected[2]))
            saved = curriculum.read_json(run/"evaluations/eval_000002.json")
            self.assertEqual(saved["curriculum_diagnostic"]["evaluation_start_level"],1)
            observed = curriculum.export_reports(Path(temp),dict(config=cfg,control_dir=str(run),baseline_final_level2_entries_with_2plus_lives=7))
            self.assertEqual(sum(observed[f"train_steps_{stage}"] for stage in curriculum.STAGES),8)


if __name__=="__main__":
    unittest.main()
