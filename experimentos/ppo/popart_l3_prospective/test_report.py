"""Small CPU fixtures for the independent prospective report."""
from copy import deepcopy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

from experiments.popart_l3_prospective import report


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def state_archive(path, rows):
    with zipfile.ZipFile(path, "w") as archive:
        for field, width in (("key", 2), ("step", 1)):
            shape = (rows, width) if width > 1 else (rows,)
            header = repr(dict(descr="<i4", fortran_order=False, shape=shape)).encode("latin1") + b"\n"
            archive.writestr(field + ".npy", b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + bytes(rows * width * 4))


def fixture(root, empty=False):
    targets = [report.target_for_game(game) for game in range(64)]
    protocol = dict(reset_root=824307159, branching_root=461903277, episodes=64, prefix_cap=10000,
        target_limit=128, targets=targets, reset_keys=[[game, game+100] for game in range(64)],
        gamma=.99, training_reward_scale=.1, paired_replicas=32, horizon=1000)
    write_json(root/"protocol.json", protocol)
    selected = set() if empty else {(0,0), (0,1), (1,2)}
    cases, games, outcomes = [], [], []
    for seed in range(3):
        for game in range(64):
            chosen = (seed,game) in selected
            entered = chosen or game==3
            target = targets[game]
            games.append(dict(seed=seed,game=game,target=target,entered_l3=entered,selected=chosen,
                reason="captured" if chosen else "gameover",eligible_count=target if chosen else 0,
                steps=1000+target if chosen else 500))
            if chosen:
                case_index = len(cases)
                cases.append(dict(seed=seed,game=game,lives=2,step=1000+target,level=3,state_row=case_index,
                    original_action=0,alternative_action=1,legal=[True,True,False,False],probabilities=[.6,.4,0.,0.],eligible_count=target))
                for replica in range(32):
                    for arm in ("original","alternative"):
                        success = (case_index==0 and arm=="alternative" and replica<16) or (case_index==1 and arm=="original" and replica<16)
                        horizon = case_index==2 and replica==31
                        outcomes.append(dict(seed=seed,game=game,replica=replica,arm=arm,reached_l4=int(success),
                            steps=1000 if horizon else (30 if arm=="alternative" else 20),discounted_return=2. if arm=="alternative" else 1.,
                            stop="horizon" if horizon else "death"))
    selection = dict(cases=cases,games=games,input_sha256={},source_sha256={})
    write_json(root/"selection.json",selection)
    state_archive(root/"states.npz",len(cases))
    with (root/"outcomes.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=report.COLUMNS);writer.writeheader();writer.writerows(outcomes)
    receipt=dict(passed=True,paired_replicas=32,horizon=1000,rows=len(outcomes),expected_rows=len(outcomes),
        **{name+"_sha256":report.digest(root/filename) for name,filename in
           (("protocol","protocol.json"),("selection","selection.json"),("states","states.npz"),("outcomes","outcomes.csv"))})
    write_json(root/"collection.json",receipt)
    return selection,outcomes


def attest_selection(root):
    receipt=json.loads((root/"collection.json").read_text())
    frozen=dict(passed=True,before_branch_outcomes=True,
        **{key:receipt[key] for key in ("protocol_sha256","selection_sha256","states_sha256")})
    write_json(root/"selection_frozen.json",frozen)
    receipt["selection_frozen_sha256"]=report.digest(root/"selection_frozen.json")
    write_json(root/"collection.json",receipt)
    return frozen,receipt


class ReportTests(unittest.TestCase):
    paths=[]

    def setUp(self):
        temporary=tempfile.TemporaryDirectory(prefix="ppo-l3-prospective-report-")
        self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name)
        self.paths.append(str(self.root))

    @classmethod
    def tearDownClass(cls):
        print("SCRATCH_PATHS_CLEANED="+json.dumps(cls.paths),flush=True)

    def test_shared_bank_denominators_case_means_and_metric_signs(self):
        fixture(self.root);data=report.load_study(self.root);summary=report.summarize(data)
        self.assertEqual((summary["unique_reset_keys"],summary["model_game_runs"]),(64,192))
        self.assertEqual(summary["overall"]["cases"],3)
        self.assertEqual(summary["overall"]["original"]["l4_rate"],1/6)
        self.assertEqual(summary["overall"]["alternative"]["l4_rate"],1/6)
        self.assertEqual(summary["overall"]["signs"]["l4_rate"],dict(win=1,tie=1,loss=1))
        self.assertEqual(summary["per_seed"][0]["cohort"]["selected"],2)
        self.assertEqual(summary["per_seed"][2]["cases"],0)
        self.assertIsNone(summary["per_seed"][2]["paired_delta"]["steps"])

    def test_targets_full_game_metadata_and_state_alignment_validated(self):
        selection,_=fixture(self.root);data=report.load_study(self.root)
        for mutate in (lambda s:s["games"].pop(),lambda s:s["games"][0].update(target=129),
                       lambda s:s["cases"][0].update(state_row=2),lambda s:s["cases"][0].update(eligible_count=1),
                       lambda s:s["cases"][0].update(alternative_action=0)):
            bad=deepcopy(selection);mutate(bad)
            with self.assertRaises(ValueError): report.validate_selection(bad,data["protocol"])

    def test_no_cross_seed_pairing_missing_or_duplicate_rows(self):
        fixture(self.root);data=report.load_study(self.root)
        for bad in (data["outcomes"][:-1],data["outcomes"][:-1]+[data["outcomes"][0]]):
            with self.assertRaises(ValueError): report.validate_pairs(data["selection"],bad)
        bad=deepcopy(data["outcomes"]);bad[0]["seed"]=2
        with self.assertRaises(ValueError): report.validate_pairs(data["selection"],bad)

    def test_horizon_nonfinite_and_l4_then_death_semantics(self):
        fixture(self.root);data=report.load_study(self.root)
        self.assertTrue(any(r["reached_l4"] and r["stop"]=="death" for r in data["outcomes"]))
        for key,value in (("steps",1001),("discounted_return",float("nan")),("stop","success")):
            bad=deepcopy(data["outcomes"]);bad[0][key]=value
            with self.assertRaises(ValueError): report.validate_pairs(data["selection"],bad)
        bad=deepcopy(data["outcomes"]);next(r for r in bad if r["stop"]=="horizon")["steps"]=999
        with self.assertRaises(ValueError): report.validate_pairs(data["selection"],bad)

    def test_collection_and_states_hashes_are_required(self):
        fixture(self.root);receipt=json.loads((self.root/"collection.json").read_text())
        receipt["passed"]=False;write_json(self.root/"collection.json",receipt)
        with self.assertRaises(ValueError): report.load_study(self.root)
        receipt["passed"]=True;write_json(self.root/"collection.json",receipt)
        (self.root/"states.npz").write_bytes((self.root/"states.npz").read_bytes()+b"\n")
        with self.assertRaises(ValueError): report.load_study(self.root)

    def test_wrong_state_row_count_is_rejected_even_with_matching_hash(self):
        selection,_=fixture(self.root)
        state_archive(self.root/"states.npz",len(selection["cases"])+1)
        receipt=json.loads((self.root/"collection.json").read_text())
        receipt["states_sha256"]=report.digest(self.root/"states.npz")
        write_json(self.root/"collection.json",receipt)
        with self.assertRaises(ValueError):report.load_study(self.root)

    def test_zero_cases_is_unknown_not_zero_effect(self):
        fixture(self.root,empty=True);summary=report.summarize(report.load_study(self.root))
        self.assertEqual(summary["overall"]["cases"],0)
        self.assertIsNone(summary["overall"]["original"]["l4_rate"])
        self.assertIsNone(summary["overall"]["paired_delta"]["discounted_return"])
        self.assertEqual(summary["overall"]["signs"]["l4_rate"],dict(win=0,tie=0,loss=0))
        report.generate(self.root,self.root/"empty.zip")
        self.assertIn("Sin casos",(self.root/"presentation/report.md").read_text(encoding="utf-8"))

    def test_attested_prebranch_flags_fingerprints_and_digest_are_checked(self):
        fixture(self.root);frozen,receipt=attest_selection(self.root)
        report.load_study(self.root)
        for key,value in (("passed",False),("before_branch_outcomes",False),
                          ("protocol_sha256","0"*64),("selection_sha256","0"*64),("states_sha256","0"*64)):
            changed=dict(frozen,**{key:value})
            write_json(self.root/"selection_frozen.json",changed)
            receipt["selection_frozen_sha256"]=report.digest(self.root/"selection_frozen.json")
            write_json(self.root/"collection.json",receipt)
            with self.subTest(key=key),self.assertRaises(ValueError):report.load_study(self.root)
        write_json(self.root/"selection_frozen.json",frozen)
        receipt["selection_frozen_sha256"]="0"*64
        write_json(self.root/"collection.json",receipt)
        with self.assertRaises(ValueError):report.load_study(self.root)

    def test_archive_includes_attestation_and_protocol_only_source(self):
        fixture(self.root)
        protocol=json.loads((self.root/"protocol.json").read_text())
        protocol["source_sha256"]={"pacman_az/maze.py":report.digest(report.ROOT/"pacman_az/maze.py")}
        write_json(self.root/"protocol.json",protocol)
        receipt=json.loads((self.root/"collection.json").read_text())
        receipt["protocol_sha256"]=report.digest(self.root/"protocol.json")
        write_json(self.root/"collection.json",receipt)
        attest_selection(self.root)
        archive=self.root/"attested.zip";report.generate(self.root,archive)
        with zipfile.ZipFile(archive) as zipped:
            manifest=json.loads(zipped.read("ARCHIVE_MANIFEST.json"))
            for name in ("selection_frozen.json","sources/pacman_az/maze.py"):
                self.assertIn(name,manifest["files_sha256"])
                self.assertEqual(hashlib.sha256(zipped.read(name)).hexdigest(),manifest["files_sha256"][name])

    def test_real_cli_self_contained_archive_preserves_inputs_and_refuses_overwrite(self):
        fixture(self.root);original={p.name:report.digest(p) for p in self.root.iterdir()}
        archive=self.root/"bundle.zip"
        command=[sys.executable,"-m","experiments.popart_l3_prospective.report","--output",str(self.root),"--archive",str(archive)]
        # Inspect the actual reporting process, not the unittest runner: simulator tests legitimately load JAX.
        probe = ("import runpy, sys\ntry:\n"
                 "    runpy.run_module('experiments.popart_l3_prospective.report', run_name='__main__')\n"
                 "finally:\n    assert 'jax' not in sys.modules, 'report loaded JAX'")
        child=subprocess.run([sys.executable,"-c",probe,*command[3:]],capture_output=True,text=True,
                             env=dict(os.environ,MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(child.returncode,0,child.stdout+child.stderr)
        for name,expected in original.items():self.assertEqual(report.digest(self.root/name),expected)
        text=(self.root/"presentation/report.md").read_text(encoding="utf-8")
        for word in ("64", "192", "prospectiva", "No es una estimación poblacional", "128", "censura"):
            self.assertIn(word,text)
        with zipfile.ZipFile(archive) as zipped:
            self.assertIsNone(zipped.testzip());manifest=json.loads(zipped.read("ARCHIVE_MANIFEST.json"))
            self.assertIn("states.npz",manifest["files_sha256"])
            self.assertIn("sources/experimentos/ppo/popart_l3_prospective/report.py",manifest["files_sha256"])
            for name,expected in manifest["files_sha256"].items():
                self.assertEqual(hashlib.sha256(zipped.read(name)).hexdigest(),expected)
            self.assertFalse(any(name.endswith(".msgpack") for name in zipped.namelist()))
        before=report.digest(archive);repeated=subprocess.run(command,capture_output=True,text=True)
        self.assertNotEqual(repeated.returncode,0);self.assertEqual(report.digest(archive),before)


if __name__=="__main__":unittest.main(verbosity=2)
