"""Tiny synthetic banks; never open the development outcomes during implementation."""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.popart_l3_ghost_rule import analyze
from experiments.popart_l3_prospective.test_report import fixture as empty_bank, state_archive, attest_selection


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def fixture(root, specs):
    bank, output = root/"bank", root/"geometry"
    bank.mkdir(); output.mkdir(); empty_bank(bank, empty=True)
    selection=json.loads((bank/"selection.json").read_text());selection["cases"]=[]
    rows=[];features=[]
    for index, (seed,game,trigger,original_wins,alternative_wins) in enumerate(specs):
        game_row=next(row for row in selection["games"] if (row["seed"],row["game"])==(seed,game))
        game_row.update(entered_l3=True,selected=True,reason="captured",eligible_count=game_row["target"])
        selection["cases"].append(dict(seed=seed,game=game,lives=2,step=1000+game_row["target"],level=3,state_row=index,
            eligible_count=game_row["target"],original_action=0,alternative_action=1,legal=[True,True,False,False],probabilities=[.6,.4,0.,0.]))
        features.append(dict(seed=seed,game=game,trigger=int(trigger),d_current=3,d_original=2 if trigger else 4,d_alternative=4 if trigger else 2))
        for replica in range(32):
            for arm,wins in (("original",original_wins),("alternative",alternative_wins)):
                rows.append(dict(seed=seed,game=game,replica=replica,arm=arm,reached_l4=int(replica<wins),steps=20 if arm=="original" else 30,
                    discounted_return=1. if arm=="original" else 2.,stop="death"))
    write_json(bank/"selection.json",selection);state_archive(bank/"states.npz",len(specs))
    with (bank/"outcomes.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=analyze.prospective.COLUMNS);writer.writeheader();writer.writerows(rows)
    receipt=json.loads((bank/"collection.json").read_text())
    receipt.update(rows=len(rows),expected_rows=len(rows),selection_sha256=analyze.digest(bank/"selection.json"),
                   states_sha256=analyze.digest(bank/"states.npz"),outcomes_sha256=analyze.digest(bank/"outcomes.csv"))
    write_json(bank/"collection.json",receipt);attest_selection(bank)
    write_json(output/"protocol.json",dict(rule=analyze.RULE,advancement_gate=analyze.GATE,before_outcomes=True,input_sha256={},source_sha256={}))
    with (output/"features.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("seed","game","trigger","d_current","d_original","d_alternative"))
        writer.writeheader();writer.writerows(features)
    write_json(output/"features_receipt.json",dict(passed=True,before_outcomes=True,
        features_sha256=analyze.digest(output/"features.csv"),protocol_sha256=analyze.digest(output/"protocol.json"),
        selection_sha256=analyze.digest(bank/"selection.json"),states_sha256=analyze.digest(bank/"states.npz"),input_sha256={},source_sha256={}))
    return bank,output


class AnalyzeTests(unittest.TestCase):
    paths=[]

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix="ppo-ghost-analysis-")
        self.addCleanup(temporary.cleanup);self.root=Path(temporary.name);self.paths.append(str(self.root))

    @classmethod
    def tearDownClass(cls):
        print("SCRATCH_PATHS_CLEANED="+json.dumps(cls.paths),flush=True)

    def test_reconstruction_groups_and_hybrid_abstention_use_all_cases(self):
        bank,out=fixture(self.root,[(0,0,True,0,32),(1,1,False,32,0)])
        summary=analyze.summarize(analyze.load_inputs(bank,out))
        self.assertEqual(summary["groups"]["triggered"]["paired_delta"]["l4_rate"],1.)
        self.assertEqual(summary["groups"]["nontriggered"]["paired_delta"]["l4_rate"],-1.)
        hybrid=summary["groups"]["hybrid_all"]
        self.assertEqual((hybrid["cases"],hybrid["paired_delta"]["l4_rate"]),(2,.5))
        self.assertEqual(hybrid["signs"]["l4_rate"],dict(win=1,tie=1,loss=0))
        self.assertEqual(summary["case_summaries"][1]["hybrid_delta"]["discounted_return"],0.)
        self.assertFalse(summary["advance_to_confirmation"])

    def test_fixed_gate_thresholds_two_seeds_and_pooled_strict_positive(self):
        def cases(counts,deltas):
            return [dict(seed=seed,game=game,trigger=True,paired_delta=dict(l4_rate=deltas[seed]))
                    for seed,count in enumerate(counts) for game in range(count)]
        self.assertTrue(analyze.advance_gate(cases((5,5,0),(1/32,1/32,0)))["advance_to_confirmation"])
        self.assertFalse(analyze.advance_gate(cases((5,4,0),(1/32,1/32,0)))["advance_to_confirmation"])
        self.assertFalse(analyze.advance_gate(cases((5,5,0),(1/32,0,0)))["advance_to_confirmation"])
        self.assertFalse(analyze.advance_gate(cases((5,5,10),(1,1,-1)))["advance_to_confirmation"])
        self.assertFalse(analyze.advance_gate([])["advance_to_confirmation"])

    def test_strict_distance_rule_has_no_cutoff_or_implicit_filters(self):
        self.assertTrue(analyze.compute_trigger(3,2,4))
        self.assertTrue(analyze.compute_trigger(100,99,101))
        self.assertFalse(analyze.compute_trigger(3,3,4))
        self.assertFalse(analyze.compute_trigger(3,2,3))
        self.assertFalse(analyze.compute_trigger(3,4,2))
        self.assertFalse(analyze.compute_trigger(None,None,None))
        self.assertFalse(analyze.compute_trigger(3,None,4))

    def test_features_attestations_and_row_coverage_precede_outcome_reader(self):
        bank,out=fixture(self.root,[(0,0,True,0,32)])
        receipt=json.loads((out/"features_receipt.json").read_text());receipt["before_outcomes"]=False
        write_json(out/"features_receipt.json",receipt)
        with patch.object(analyze.prospective,"load_study") as reader:
            with self.assertRaises(ValueError):analyze.load_inputs(bank,out)
            reader.assert_not_called()
        receipt["before_outcomes"]=True;write_json(out/"features_receipt.json",receipt)
        text=(out/"features.csv").read_text();(out/"features.csv").write_text(text+text.splitlines()[-1]+"\n")
        receipt["features_sha256"]=analyze.digest(out/"features.csv");write_json(out/"features_receipt.json",receipt)
        with patch.object(analyze.prospective,"load_study") as reader:
            with self.assertRaises(ValueError):analyze.load_inputs(bank,out)
            reader.assert_not_called()

    def test_feature_trigger_must_reconstruct_and_outcomes_pairing_must_match(self):
        bank,out=fixture(self.root,[(0,0,True,0,32)])
        path=out/"features.csv";path.write_text(path.read_text().replace("0,0,1,3,2,4","0,0,0,3,2,4"))
        receipt=json.loads((out/"features_receipt.json").read_text());receipt["features_sha256"]=analyze.digest(path)
        write_json(out/"features_receipt.json",receipt)
        with self.assertRaises(ValueError):analyze.load_inputs(bank,out)
        path.write_text(path.read_text().replace("0,0,0,3,2,4","0,0,1,3,2,4"))
        receipt["features_sha256"]=analyze.digest(path);write_json(out/"features_receipt.json",receipt)
        outcomes=bank/"outcomes.csv";lines=outcomes.read_text().splitlines();outcomes.write_text("\n".join(lines[:-1])+"\n")
        collection=json.loads((bank/"collection.json").read_text());collection["outcomes_sha256"]=analyze.digest(outcomes)
        write_json(bank/"collection.json",collection)
        with self.assertRaises(ValueError):analyze.load_inputs(bank,out)
        outcomes.write_text("\n".join(lines[:-1]+[lines[1]])+"\n")
        collection["outcomes_sha256"]=analyze.digest(outcomes);write_json(bank/"collection.json",collection)
        with self.assertRaises(ValueError):analyze.load_inputs(bank,out)

    def test_a_tuned_cutoff_protocol_is_rejected_before_unsealing(self):
        bank,out=fixture(self.root,[(0,0,True,0,32)])
        protocol=json.loads((out/"protocol.json").read_text());protocol["rule"]["distance_cutoff"]=5
        write_json(out/"protocol.json",protocol)
        receipt=json.loads((out/"features_receipt.json").read_text());receipt["protocol_sha256"]=analyze.digest(out/"protocol.json")
        write_json(out/"features_receipt.json",receipt)
        with patch.object(analyze.prospective,"load_study") as reader:
            with self.assertRaises(ValueError):analyze.load_inputs(bank,out)
            reader.assert_not_called()

    def test_bootstrap_resamples_shared_game_clusters_not_individual_cases(self):
        cases=[dict(seed=0,game=0,paired_delta=dict(l4_rate=1.)),dict(seed=1,game=0,paired_delta=dict(l4_rate=-1.)),
               dict(seed=2,game=1,paired_delta=dict(l4_rate=1.))]
        interval=analyze.cluster_interval(cases,repetitions=400,seed=7)
        self.assertEqual(interval["clusters"],2);self.assertEqual(interval["sampling_unit"],"shared_game_id")
        self.assertEqual((interval["lower"],interval["upper"]),(0.,1.))
        self.assertEqual(interval,analyze.cluster_interval(list(reversed(cases)),repetitions=400,seed=7))
        self.assertIsNone(analyze.cluster_interval(cases[:2])["lower"])

    def test_zero_triggers_keeps_effect_unknown_and_hybrid_zero_without_advance(self):
        bank,out=fixture(self.root,[(0,0,False,0,32)])
        summary=analyze.summarize(analyze.load_inputs(bank,out))
        self.assertIsNone(summary["groups"]["triggered"]["paired_delta"]["l4_rate"])
        self.assertEqual(summary["groups"]["hybrid_all"]["paired_delta"]["l4_rate"],0.)
        self.assertFalse(summary["advance_to_confirmation"])

    def test_real_cli_outputs_and_verified_zip_preserve_bank_and_refuse_overwrite(self):
        specs=[(seed,game,True,0,1) for seed in (0,1) for game in range(5)]
        bank,out=fixture(self.root,specs);before={path.name:analyze.digest(path) for path in bank.iterdir()}
        archive=self.root/"analysis.zip"
        command=[sys.executable,"-m","experiments.popart_l3_ghost_rule.analyze","--bank",str(bank),"--output",str(out),"--archive",str(archive)]
        # Inspect the CLI process; unrelated geometry tests may have imported JAX in the test runner.
        probe = ("import runpy, sys\ntry:\n"
                 "    runpy.run_module('experiments.popart_l3_ghost_rule.analyze', run_name='__main__')\n"
                 "finally:\n    assert 'jax' not in sys.modules, 'analysis CLI imported JAX'")
        child=subprocess.run([sys.executable,"-c",probe,*command[3:]],capture_output=True,text=True,
                             env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",MPLBACKEND="Agg"))
        self.assertEqual(child.returncode,0,child.stdout+child.stderr)
        summary=json.loads((out/"summary.json").read_text());self.assertTrue(summary["advance_to_confirmation"])
        for name,expected in before.items():self.assertEqual(analyze.digest(bank/name),expected)
        text=(out/"report.md").read_text(encoding="utf-8")
        for label in ("no es una prueba", "partida", "abstención", "confirmación", "1000"):
            self.assertIn(label,text)
        self.assertTrue((out/"case_summary.csv").is_file());self.assertTrue((out/"ghost_rule.png").is_file())
        with zipfile.ZipFile(archive) as zipped:
            self.assertIsNone(zipped.testzip());manifest=json.loads(zipped.read("ARCHIVE_MANIFEST.json"))
            self.assertIn("bank/outcomes.csv",manifest["files_sha256"])
            self.assertIn("features.csv",manifest["files_sha256"])
            for name,expected in manifest["files_sha256"].items():
                import hashlib
                self.assertEqual(hashlib.sha256(zipped.read(name)).hexdigest(),expected)
        old=analyze.digest(archive);again=subprocess.run(command,capture_output=True,text=True)
        self.assertNotEqual(again.returncode,0);self.assertEqual(analyze.digest(archive),old)


if __name__=="__main__":unittest.main(verbosity=2)
