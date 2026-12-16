"""CPU-only report fixtures; scratch is retained for parent-owned cleanup."""
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from experiments.popart_l3_paired_pilot import report


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,document):
    path.write_text(json.dumps(document,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def fixture(root):
    cases=[]
    for seed,game,life,stratum in ((0,2,1,"immediate_alt"),(0,5,2,"immediate_alt"),(1,7,3,"no_immediate_alt")):
        cases.append(dict(seed=seed,game=game,life=life,stratum=stratum,id=f"s{seed}_g{game}_l{life}",
            offsets=[dict(offset=offset,original_action=0,alternative_action=1,legal=[True,True,False,False],
                probabilities=[.6,.4,0.,0.],step=100-offset,lives=4-life,level=3) for offset in (0,5,15)]))
    selection=dict(cases=cases,protocol=dict(paired_replicas=32,horizon=1000,gamma=.99,training_reward_scale=.1,offsets=[0,5,15]),
        pools=[dict(seed=2,stratum="no_immediate_alt",total_deaths=1,eligible_deaths=0,eligible_games=0,selected=0,
                    shortfall=3,exclusion_counts={"window":1})],input_sha256={},source_sha256={})
    write_json(root/"selection.json",selection)
    rows=[]
    for case_index,case in enumerate(cases):
        for offset in (0,5,15):
            for replica in range(32):
                for arm in ("original","alternative"):
                    success=(case_index==0 and arm=="alternative" and replica<16) or (case_index==1 and arm=="original" and replica<16)
                    horizon=case_index==2 and replica==31
                    cut=case_index==2 and replica==30
                    rows.append(dict(seed=case["seed"],game=case["game"],life=case["life"],stratum=case["stratum"],
                        offset=offset,replica=replica,arm=arm,reached_l4=int(success),steps=1000 if horizon else (30 if arm=="alternative" else 20),
                        discounted_return=2. if arm=="alternative" else 1.,stop="horizon" if horizon else ("cut" if cut else "death")))
    with (root/"outcomes.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=report.COLUMNS);writer.writeheader();writer.writerows(rows)
    receipt=dict(passed=True,selection_sha256=digest(root/"selection.json"),outcomes_sha256=digest(root/"outcomes.csv"),
        rows=len(rows),expected_rows=len(rows),paired_replicas=32,horizon=1000)
    write_json(root/"collection.json",receipt)
    return selection,rows


class ReportTests(unittest.TestCase):
    scratch=[]

    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix="ppo-l3-report-"))
        self.scratch.append(str(self.root))

    @classmethod
    def tearDownClass(cls):
        print("RETAINED_SCRATCH_PATHS="+json.dumps(cls.scratch),flush=True)

    def test_valid_pairing_case_weighted_means_and_l4_signs(self):
        fixture(self.root)
        data=report.load_study(self.root)
        summary=report.summarize(data)
        self.assertEqual(summary["selected_cases"],3)
        self.assertEqual(len(summary["case_offsets"]),9)
        group=next(row for row in summary["by_stratum_offset"] if row["stratum"]=="immediate_alt" and row["offset"]==5)
        self.assertEqual(group["cases"],2)
        self.assertEqual((group["l4_positive_cases"],group["l4_tied_cases"],group["l4_negative_cases"]),(1,0,1))
        self.assertEqual(group["paired_delta"]["l4_rate"],0.)
        self.assertEqual(group["paired_delta"]["steps"],10.)
        self.assertEqual(group["paired_delta"]["discounted_return"],1.)
        self.assertEqual(group["weighting_unit"],"selected_death_case")

    def test_missing_duplicate_replica_or_extra_case_rejected(self):
        selection,rows=fixture(self.root)
        data=report.load_study(self.root)
        for bad in (data["outcomes"][:-1],data["outcomes"][:-1]+[data["outcomes"][0]]):
            with self.assertRaises(ValueError): report.validate_pairs(data["selection"],bad)
        changed=deepcopy(data["outcomes"]);changed[0]["game"]=63
        with self.assertRaises(ValueError): report.validate_pairs(data["selection"],changed)

    def test_collection_sha_mismatch_or_unpassed_rejected_without_writes(self):
        fixture(self.root)
        original=set(self.root.iterdir())
        receipt=json.loads((self.root/"collection.json").read_text())
        receipt["passed"]=False;write_json(self.root/"collection.json",receipt)
        with self.assertRaises(ValueError): report.load_study(self.root)
        receipt["passed"]=True;write_json(self.root/"collection.json",receipt)
        (self.root/"outcomes.csv").write_bytes((self.root/"outcomes.csv").read_bytes()+b"\n")
        with self.assertRaises(ValueError): report.load_study(self.root)
        self.assertEqual(set(self.root.iterdir()),original)

    def test_horizon_is_censored_but_l4_then_death_is_valid(self):
        fixture(self.root);data=report.load_study(self.root);summary=report.summarize(data)
        row=next(row for row in summary["case_offsets"] if row["seed"]==1 and row["offset"]==0)
        self.assertEqual(row["original"]["stops"]["horizon"],1)
        self.assertEqual(row["original"]["stops"]["cut"],1)
        self.assertTrue(any(row["reached_l4"]==1 and row["stop"]=="death" for row in data["outcomes"]))
        bad=deepcopy(data["outcomes"]);next(row for row in bad if row["stop"]=="horizon")["steps"]=999
        with self.assertRaises(ValueError): report.validate_pairs(data["selection"],bad)

    def test_nonfinite_returns_illegal_stop_and_invalid_offsets_rejected(self):
        fixture(self.root);data=report.load_study(self.root)
        for key,value in (("discounted_return",float("nan")),("discounted_return",float("inf")),("steps",1001),("stop","success"),("offset",10)):
            bad=deepcopy(data["outcomes"]);bad[0][key]=value
            with self.assertRaises(ValueError): report.validate_pairs(data["selection"],bad)

    def test_predeclared_actions_ties_and_same_window_checked(self):
        fixture(self.root);data=report.load_study(self.root)
        bad=deepcopy(data["selection"]);bad["cases"][0]["offsets"][0]["alternative_action"]=0
        with self.assertRaises(ValueError): report.validate_selection(bad)
        bad=deepcopy(data["selection"]);bad["cases"][0]["offsets"][1]["step"]-=1
        with self.assertRaises(ValueError): report.validate_selection(bad)
        tie=deepcopy(data["selection"])
        for snapshot in tie["cases"][0]["offsets"]:
            snapshot.update(legal=[True]*4,probabilities=[.4,.2,.2,.2])
        report.validate_selection(tie)
        tie["cases"][0]["offsets"][0]["alternative_action"]=2
        with self.assertRaises(ValueError): report.validate_selection(tie)

    def test_protocol_values_and_empty_stratum_are_explicit(self):
        selection, rows = fixture(self.root)
        selection["protocol"]["gamma"] = .5
        write_json(self.root/"selection.json",selection)
        receipt=json.loads((self.root/"collection.json").read_text())
        receipt["selection_sha256"]=digest(self.root/"selection.json")
        write_json(self.root/"collection.json",receipt)
        with self.assertRaises(ValueError): report.load_study(self.root)
        selection["protocol"]["gamma"] = .99
        report.validate_selection(selection)
        one=deepcopy(selection)
        one["cases"]=[case for case in one["cases"] if case["stratum"]=="immediate_alt"]
        data=dict(selection=one,outcomes=[row for row in rows if row["stratum"]=="immediate_alt"])
        summary=report.summarize(data)
        folder=self.root/"empty-stratum-figures";folder.mkdir()
        report.draw_figures(summary,folder)
        self.assertEqual(len(list(folder.glob("*.png"))),2)
        self.assertFalse(any(row["stratum"]=="no_immediate_alt" for row in summary["by_stratum_offset"]))

    def test_input_bytes_must_remain_unchanged_during_reporting(self):
        fixture(self.root)
        def changed_inputs(summary, folder):
            path=self.root/"outcomes.csv"
            path.write_bytes(path.read_bytes()+b"\n")
            receipt=json.loads((self.root/"collection.json").read_text())
            receipt["outcomes_sha256"]=digest(path)
            write_json(self.root/"collection.json",receipt)
        with patch.object(report,"draw_figures",side_effect=changed_inputs):
            with self.assertRaises(ValueError): report.generate(self.root,self.root/"should-not-exist.zip")
        self.assertFalse((self.root/"should-not-exist.zip").exists())

    def test_cli_creates_readable_reports_and_verified_archive_without_overwrite(self):
        fixture(self.root);archive=self.root/"bundle.zip"
        command=[sys.executable,"-m","experiments.popart_l3_paired_pilot.report","--output",str(self.root),"--archive",str(archive)]
        completed=subprocess.run(command,capture_output=True,text=True,env=dict(os.environ,MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(completed.returncode,0,completed.stdout+completed.stderr)
        for name in ("summary.json","report.md","paired_continuations.png"):
            self.assertTrue((self.root/"presentation"/name).is_file())
        text=(self.root/"presentation/report.md").read_text(encoding="utf-8")
        self.assertIn("No es una estimación poblacional",text)
        self.assertIn("1000",text);self.assertIn("censura",text)
        self.assertIn("shortfall",text)
        with zipfile.ZipFile(archive) as zipped:
            self.assertIsNone(zipped.testzip())
            manifest=json.loads(zipped.read("ARCHIVE_MANIFEST.json"))
            for name,expected in manifest["files_sha256"].items():
                self.assertEqual(hashlib.sha256(zipped.read(name)).hexdigest(),expected)
            self.assertFalse(any(name.endswith(".msgpack") for name in zipped.namelist()))
        before=digest(archive)
        repeated=subprocess.run(command,capture_output=True,text=True)
        self.assertNotEqual(repeated.returncode,0);self.assertEqual(digest(archive),before)
        self.assertNotIn("jax",sys.modules)


if __name__=="__main__": unittest.main(verbosity=2)
