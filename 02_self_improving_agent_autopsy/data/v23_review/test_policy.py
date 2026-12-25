"""Offline tests. The speed trial below is entirely synthetic."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from depth_policy import DepthPolicy
import replay
from policy_trial import assess


def _synthetic_trial():
    pairs = []
    for i in range(5):
        initial = {f"{i}-family-{j}": j == 0 for j in range(8)}
        retained = {v: j < 5 for j, v in enumerate(initial)}
        old = {"policy":"fixed", "spine":"toy", "recipe":"toy-r", "checkpoint":"toy-start",
               "hardware":"toy", "protocol":"two-checks", "wall_s":100, "gpu_s":150, "max_kl":0.01,
               "firewall_ok":True, "core_exact":True, "paired_gate_ok":True,
               "restart_ok":True, "complete_costs":True, "immediate":dict(retained), "delayed":dict(retained)}
        new = dict(copy.deepcopy(old), policy="adaptive", wall_s=80, gpu_s=140)
        pairs.append({"seed":i, "incumbent":old, "challenger":new, "initial":initial})
    return {"scope":"internal_transfer", "reserved_families_excluded":True, "pairs":pairs}


class PolicyTests(unittest.TestCase):
    def test_none_of_the_trace_contains_prompts_or_solutions(self):
        for name in ("waves.jsonl","later_waves.jsonl"):
            for line in replay.DATA.with_name(name).read_text().splitlines():
                record = json.loads(line)
                self.assertEqual(set(record), {"worker","wave","depth","ts","seconds","eligible","strict","all_recoveries"})
                self.assertLessEqual(set(record["strict"]),set(record["eligible"]))
                self.assertLessEqual(set(record["eligible"]),set(record["all_recoveries"]))
                for value in record["all_recoveries"]:
                    self.assertRegex(value, "^[a-f0-9]{16}$")

    def test_replay_can_be_regenerated(self):
        expected = json.loads(replay.DATA.with_name("replay.json").read_text())
        self.assertEqual(replay.all_results(), expected)

    def test_restarted_replay_matches_uninterrupted_decisions(self):
        trace = [json.loads(l) for l in replay.DATA.read_text().splitlines()]
        blocks = replay.blocks_from(trace)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"policy.json"
            for action in ("adaptive","adaptive23"):
                self.assertEqual(replay.replay(blocks,action), replay.replay(blocks,action,restart_at=(35,path)))
            with self.assertRaises(ValueError):
                DepthPolicy.load(path, "different-recipe")
            x = json.loads(path.read_text())
            x["counts"][0] += 1
            path.write_text(json.dumps(x))
            with self.assertRaises(ValueError):
                DepthPolicy.load(path, replay.CONTEXT)

    def test_repeated_composition_never_earns_extra_credit(self):
        p = DepthPolicy("test")
        self.assertEqual(p.observe("a",2,100,["x","x"]),1)
        self.assertEqual(p.observe("b",2,100,["x"]),0)
        with self.assertRaises(ValueError):
            p.observe("a",3,1,["z"])
        self.assertEqual(sum(p.gains),1)

    def test_invalid_cost_and_action_are_rejected(self):
        p = DepthPolicy("test")
        for cost in (0, -5, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                p.observe("event", 2, cost, ["z"])
        for actions in ([],[0,2],[3,4],[True]):
            with self.assertRaises(ValueError):
                p.choose(actions)
        self.assertEqual(sum(p.counts),0)

    def test_uses_cost_and_bounds_exploration(self):
        p = DepthPolicy("test")
        p.observe("1",2,100,["a"])
        p.observe("2",3,10,["b"])
        self.assertEqual(p.choose((2,3)),3)
        for i in range(3,10):
            p.observe(str(i),3,10,[str(i)])
        self.assertEqual(p.choose((2,3)),2)


class TrialTests(unittest.TestCase):
    def test_speed_trial_never_promotes_a_model(self):
        result = assess(_synthetic_trial())
        self.assertTrue(result["qualifies_for_policy_canary"])
        self.assertFalse(result["model_publication_authorized"])

    def test_single_invalid_pair_vetoes_the_policy_change(self):
        for k,v in (("wall_s",86),("gpu_s",151),("max_kl",0.082),("firewall_ok",False),
                    ("core_exact",False),("paired_gate_ok",False),("restart_ok",False),("complete_costs",False)):
            trial = _synthetic_trial()
            trial["pairs"][4]["challenger"][k] = v
            self.assertFalse(assess(trial)["qualifies_for_policy_canary"])

    def test_compensating_gains_cannot_hide_forgetting(self):
        trial = _synthetic_trial()
        row = trial["pairs"][0]["challenger"]["delayed"]
        row["0-family-4"],row["0-family-5"] = False,True
        self.assertFalse(assess(trial)["qualifies_for_policy_canary"])

    def test_invalid_pairing_or_cost_cannot_be_scored(self):
        for k,v in (("recipe","changed"),("protocol","changed"),("wall_s",0),("gpu_s",float("nan"))):
            trial = _synthetic_trial()
            trial["pairs"][0]["challenger"][k] = v
            with self.assertRaises(ValueError):
                assess(trial)
        for field in ("initial","seed"):
            trial = _synthetic_trial()
            trial["pairs"][3][field] = trial["pairs"][0][field]
            with self.assertRaises(ValueError):
                assess(trial)


if __name__ == "__main__":
    unittest.main()
