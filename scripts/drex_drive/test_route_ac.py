"""Synthetic tests through the real geometry/dynamics and mocked Drex/raw scorer."""

from copy import deepcopy
from math import cos, sin
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import route_ac as ac
from . import route_ac_worker as worker
from .route_geometry import GeometryError
from .simulation import Vehicle
from .test_route_geometry import axis


class Tensor:
    def __init__(self, value):
        self.value = value

    def tolist(self):
        return self.value


class Model:
    def __init__(self, strip=False, truncate=False):
        self.model = self
        self.strip = strip
        self.truncate = truncate

    def prepare(self, rows, max_length):
        request, = rows
        included = ac.FIELD in request["state"]["action_effects"]["forecast"]["maintain"]
        ids = [42, 7] + ([11] if included and not self.strip else [])
        if self.truncate and max_length == 2048:
            ids.pop()
        return type("Batch", (), {"inputs":{"input_ids":Tensor([ids]),"attention_mask":Tensor([[1]*len(ids)])}})()

    def choose(self, request):
        action = "slow" if ac.FIELD in request["state"]["action_effects"]["forecast"]["maintain"] else "maintain"
        return action, {a:float(a == action) for a in request["question"]["criteria"]}


def pack(radius=None, actors=(), speed=5.):
    return {"origin":[0.,0.,0.],"axis":axis(radius),"speed_mps":speed,"ego":[-1.,3.,2.],"actors":list(actors)}


def actor(x=15., y=0., velocity=(0.,0.), yaw=0.):
    return {"id":"lead","type":"VEHICLE","pose":[x,y,yaw],"size":[4.,2.],"velocity":list(velocity)}


def raw(progress, **override):
    row = {k:1. for k in worker.METRICS}
    row.update(ego_progress=progress, **override)
    row[worker.PDM] = row["no_at_fault_collisions"] * (5*progress+9)/14
    return row


class RouteAC(unittest.TestCase):
    def test_worker_entrypoints_and_scored_smoke_binding(self):
        for stage in ("inventory", "admit", "predict", "score"):
            with self.subTest(stage=stage), self.assertRaises(SystemExit) as exc, patch("sys.stdout"):
                worker.parser().parse_args([stage, "--help"])
            self.assertEqual(exc.exception.code, 0)
        code = worker.code("1" * 40, "2" * 64)
        self.assertEqual(set(code["files"]), set(worker.FILES))
        self.assertTrue(all(len(h) == 64 for h in code["files"].values()))
        token, digest = "0" * 16, "3" * 64
        runtime = {"identity": {"weights_sha256": digest}, "gpu": "synthetic"}
        plan = {"attempt": "attempt-001", "scorer": {}, "runtime": runtime, "selected": [{"token": token}]}
        receipt = {"status": "smoke_verified", "experiment": worker.EXPERIMENT, "manifest_sha256": digest,
                   "scorer": {}, "attempt": "attempt-001", "mode": "smoke", "pairs": {token: digest},
                   "smoke_token": token, "runtime": runtime, "smoke_prediction_pair_sha256": digest}
        args = SimpleNamespace(smoke_score="synthetic score path", smoke_score_sha256=digest)
        with patch.object(worker, "read", return_value=(receipt, digest)):
            self.assertEqual(worker.read_smoke(args, plan, digest), (receipt, digest))
            receipt["smoke_prediction_pair_sha256"] = "not a hash"
            with self.assertRaisesRegex(ValueError, "Scored smoke prediction pair"):
                worker.read_smoke(args, plan, digest)

    def test_straight_geometry_parity_and_stop(self):
        for timing in ("maintain", "stop"):
            actual, original = [], []

            def choose(request):
                original.append(request)
                return timing, None

            def select(request, _augmented, _gate):
                actual.append(request)
                return timing, {}

            straight = ac.straight.build_plan(
                {"token":"synthetic", "speed_mps":5., "leaders":[], "corridor_objects":[],
                 "ego_bounds":{"rear_m":-1.,"front_m":3.}},
                choose,"baseline","corridor-preview","standard")
            result = ac.rollout(ac.Scene(pack()),select,"a_curve")
            self.assertEqual(len(result["poses"]),40)
            self.assertEqual(len(actual),8)
            self.assertEqual(original,actual)
            for row, reference in zip(result["poses"],straight["poses"]):
                self.assertAlmostEqual(row[0],reference[0],delta=1e-8)
                self.assertEqual(row[1:],reference[1:])
            if timing == "stop":
                self.assertEqual(result["poses"][-1],result["poses"][-20])

    def test_signed_gap_unrounded_gate_and_same_lead(self):
        scene = ac.Scene(pack(actors=[actor(velocity=(4.999,0.))]))
        req, gate = scene.request(Vehicle(0.,5.),0,"maintain",None)
        radar = req["state"]["lead_radar"]
        self.assertEqual(radar["range_m"],10)
        self.assertEqual(radar["closing_speed_mps"],0)
        self.assertEqual(gate,"closing")
        effect = req["state"]["action_effects"]["forecast"]["maintain"]
        self.assertEqual(effect[ac.FIELD],6.)
        self.assertEqual(ac.straight.lead_brake_gap_gate(True,0.),"zero")
        self.assertEqual(ac.straight.lead_brake_gap_gate(True,-.001),"opening")
        self.assertEqual(ac.straight.lead_brake_gap_gate(False,None),"no_leader")
        with self.assertRaises(ValueError):
            ac.straight.lead_brake_gap_gate(True,float("nan"))

    def test_curved_mock_pair_and_raw_score(self):
        r, s = 34, 17
        scene = ac.Scene(pack(r,[actor(r*sin(s/r),r*(1-cos(s/r)),yaw=s/r)]))
        seed = []
        arms = ac.model_pair(scene,Model(),seed.append)
        self.assertEqual(seed,[ac.SEED,ac.SEED])
        a,c = (arms[k] for k in ac.ARMS)
        self.assertEqual(a["decisions"][0]["gate"],"closing")
        self.assertEqual(c["decisions"][0]["gate"],"closing")
        request, _ = scene.request(Vehicle(0.,5.),0,"maintain",None)
        self.assertEqual(c["decisions"][0]["request_sha256"],ac.straight.digest(request))
        self.assertEqual(a["decisions"][0]["request_sha256"],ac.straight.digest(ac.night.without_brake_gap(request)))
        self.assertGreater(a["stations_m"][-1],c["stations_m"][-1])
        self.assertGreater(a["poses"][-1][1],1.)
        binding = {"token":"synthetic","session_id":"drive-a"}
        case = {"scene":binding,**arms}
        worker.check_pair(scene,case,binding)
        checked = []

        def score(poses):
            checked.append(poses)
            return raw(.75 if poses == c["poses"] else .5)

        scored = worker.evaluate_pair(case,binding,"pair_sha",score)
        self.assertEqual(checked,[a["poses"],c["poses"]])
        self.assertEqual(scored["delta"]["ego_progress"],.25)
        forged = deepcopy(case)
        forged["a_curve"]["poses"][4][1] += .1
        with self.assertRaisesRegex(ValueError,"reconstruction"):
            worker.check_pair(scene,forged,binding)
        summary = worker.analyse([scored])
        self.assertEqual(summary["status"],"diagnostic_pass")
        self.assertIsNone(summary["bootstrap"]["percentile_95"][worker.PDM])
        other = deepcopy(scored)
        other["scene"] = {"token":"other","session_id":"drive-b"}
        other["delta"][worker.PDM] = -.01
        other["delta"]["ego_progress"] = -.02
        other["delta"]["time_to_collision_within_bound"] = -.1
        summary = worker.analyse([scored,other])
        self.assertEqual(summary["status"],"rejected")
        self.assertEqual(summary["bootstrap"]["replicates"],20000)
        self.assertEqual(summary["bootstrap"]["percentile_95"][worker.PDM][0],-.01)
        self.assertEqual(summary["bootstrap"]["percentile_95"]["ego_progress"], [-.02, .25])
        self.assertEqual(summary["bootstrap"]["percentile_95"]["time_to_collision_within_bound"], [-.1, 0.])
        self.assertIsNone(summary["bootstrap"]["percentile_95"]["lane_keeping"])

    def test_fail_closed_invalid_leak_overlap_unobservable_and_tokenizer(self):
        data = pack(actors=[actor(2.)])
        with self.assertRaisesRegex(GeometryError,"initial_overlap"):
            ac.Scene(data)
        data = pack(actors=[actor(18.,velocity=(30.,0.))])
        with self.assertRaisesRegex(GeometryError,"projection"):
            ac.Scene(data)
        data = pack()
        data["future_tracks"] = []
        with self.assertRaisesRegex(ValueError,"unexpected"):
            ac.Scene(data)
        data = pack(actors=[{**actor(),"cache_path":"scorer-only"}])
        with self.assertRaisesRegex(ValueError,"unexpected"):
            ac.Scene(data)
        scene = ac.Scene(pack(actors=[actor()]))
        with self.assertRaisesRegex(RuntimeError,"truncation"):
            ac.model_pair(scene,Model(truncate=True),lambda _:None)
        with self.assertRaisesRegex(RuntimeError,"erased"):
            ac.model_pair(scene,Model(strip=True),lambda _:None)


if __name__ == "__main__":
    unittest.main()
