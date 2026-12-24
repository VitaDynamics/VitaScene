"""Offline end-to-end reconstruction. Only the model responses are scripted."""

import hashlib
import json
import runpy
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from vbotscene.asset_manifest import BUNDLED_ASSETS
from vbotscene.author import client, full_scene
from vbotscene.author.draft_recovery import RequestBudgetExhausted
from vbotscene.author.output_budget import TruncationLimit, checked_calls


def studio_actions():
    """Describe the first room in examples/synthetic_scan.py in its original metric frame."""
    # Wall centrelines put the inner faces at x=0,6 and y=-3,3.
    corners = [[-0.06, -3.06], [6.06, -3.06], [6.06, 3.06], [-0.06, 3.06]]
    pairs = [[0, 1], [4, 5], [9, 10], [14, 15]]
    walls = [
        {"id": f"w{i}", "kind": "wall", "a": corners[i], "b": corners[(i + 1) % 4], "frames": pair}
        for i, pair in enumerate(pairs)
    ]
    yield "inspect_structure", {"frames": [index for pair in pairs for index in pair]}
    yield (
        "draft_structure",
        {
            "height": 2.8,
            "floors": [[0, -3, 6, 3]],
            "rooms": [{"id": "studio", "label": "Living room", "xy": [3, 0]}],
            "edges": walls,
        },
    )
    yield "select_structure", {"version": 0, "evidence": "Four measured walls", "unresolved": []}

    cabinet = {
        "uid": "cabinet",
        "assembly": "storage",
        "asset": "wardrobeHingedWide",
        "position": [2.15, 2.69, 0],
        "size": [1.7, 0.58, 2.1],
        "turn": 0,
        "color": "#458482",
        "frames": [12, 13],
    }
    bench = {
        "uid": "seat",
        "assembly": "bench",
        "asset": "bench",
        "position": [4.1, -2.58, 0],
        "size": [2.2, 0.76, 0.55],
        "turn": 2,
        "color": "#458482",
        "frames": [2, 3],
    }
    yield "inspect_items", {"frames": cabinet["frames"] + bench["frames"]}
    yield (
        "search_assets",
        {
            "queries": [
                {"query": "wardrobe", "size": cabinet["size"]},
                {"query": "bench", "size": bench["size"]},
            ]
        },
    )
    yield "edit_items", {"upsert": [cabinet, bench]}
    yield "select_items", {"version": 0, "pending": []}
    yield "name_rooms", {"rooms": [{"key": "H1.1", "adjective": "温馨", "function": "客厅"}]}


class AuthoringTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_reconstruction_recovers_one_truncation_and_publishes_named_scene(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan.py"
        scan, out = self.root / "scan", self.root / "result"
        runpy.run_path(str(example))["generate"](scan, rooms=1)
        actions = iter(studio_actions())
        sent = []
        continued = set()

        def complete(messages, tools):
            for msg in messages:
                if msg["role"] == "assistant":
                    call = msg["tool_calls"][0]
                    self.assertEqual(msg["reasoning_content"], "mock-state-" + call["id"])
                    continued.add(call["function"]["name"])
            offered = {tool["function"]["name"]: tool["function"] for tool in tools}
            finish = "tool_calls"
            if "observe_room" in offered:
                name, args = "observe_room", {"items": [], "links": []}
            elif "resolve_structure" in offered:
                name = "resolve_structure"
                cases = offered[name]["parameters"]["properties"]
                args = {key: "unknown" for key in cases}
            elif "edit_items" in offered and "edit_items" not in sent and "search_assets" in sent:
                # A truncated envelope can contain a complete first call. It must never be applied.
                name, args, finish = "edit_items", {"remove": ["cabinet"]}, "length"
            else:
                name, args = next(actions)
            self.assertIn(name, offered)
            if name == "name_rooms":
                self.assertNotIn("image_url", json.dumps(messages))
            if name == "inspect_structure":
                self.assertIn("data:image/jpeg;base64,", json.dumps(messages))
            sent.append(name)
            call = {
                "id": f"call_{len(sent)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            message = dict(
                role="assistant", tool_calls=[call], reasoning_content="mock-state-" + call["id"]
            )
            response = dict(
                choices=[dict(finish_reason=finish, message=message)], usage=dict(total_tokens=50)
            )
            return client._parse(json.dumps(response).encode(), "unused-test-secret", 8192)

        complete.model = "synthetic"
        complete.request_limit = 34
        summary = full_scene.run(
            scan,
            BUNDLED_ASSETS,
            out,
            complete,
            inventory=True,
            identity_review="repair",
            associate_views=True,
            refine_wall_faces=True,
        )
        self.assertIsNone(next(actions, None))
        self.assertIn("inspect_structure", continued)
        self.assertIn("inspect_items", continued)
        for log in out.rglob("*.json"):
            self.assertNotIn(b"mock-state-", log.read_bytes(), log.name)
        self.assertEqual(summary["calls"], len(sent))
        self.assertEqual(summary["tokens"], 50 * len(sent))
        usage = json.loads((out / "usage.json").read_bytes())
        first = sent.index("edit_items")
        self.assertEqual(usage[first]["tools"], [])
        self.assertEqual(usage[first]["usage"]["output_error"], "length")
        self.assertEqual(usage[first + 1]["retry"], 1)
        self.assertEqual(usage[first + 1]["tools"], ["edit_items"])

        export = out / "items/export"
        self.assertEqual(summary["items"]["selected"], 0)
        for filename in ("full.glb", "low.glb"):
            data = (export / filename).read_bytes()
            self.assertEqual(struct.unpack_from("<4sII", data), (b"glTF", 2, len(data)))
        objects = json.loads((export / "refined_scene.json").read_bytes())["objects"]
        furniture = {obj["id"]: obj["items"][0] for obj in objects if obj["role"] == "furniture"}
        self.assertEqual(furniture["cabinet"][:4], ["wardrobeHingedWide", 2.15, 2.69, 0])
        self.assertEqual(furniture["seat"][:4], ["bench", 4.1, -2.58, 0])
        evidence = json.loads((export / "evidence.json").read_bytes())["items"]
        self.assertEqual(evidence["seat"]["frames"], [2, 3])
        self.assertEqual(evidence["cabinet"]["color"], "#458482")

        plan = (export / "rooms.json").read_bytes()
        self.assertAlmostEqual(json.loads(plan)["summary"]["area_m2"], 36)
        names = json.loads((out / "items/room_names.json").read_bytes())
        self.assertEqual(names["status"], "accepted")
        self.assertEqual(names["rooms_sha256"], hashlib.sha256(plan).hexdigest())
        self.assertEqual(list(names["names"].values()), ["温馨的客厅"])

    def test_truncation_cannot_exceed_one_retry_or_scene_budget(self):
        for limit, error in [(1, RequestBudgetExhausted), (3, TruncationLimit)]:
            with self.subTest(limit=limit):
                complete = Mock(return_value=checked_calls([], {"finish": "length"}))
                meter = full_scene.Meter(complete, self.root / "usage.json", limit=limit)
                with self.assertRaises(error):
                    meter([], [])
                self.assertEqual(complete.call_count, min(2, limit))
                self.assertTrue(all(event["tools"] == [] for event in meter.events))
