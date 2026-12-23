"""Offline checks for the packaged kit, query protocol and physical placement."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vitascene.asset_manifest import BUNDLED_ASSETS, manifest, mount_warnings
from vitascene.author.audit import inventory
from vitascene.author.catalog import Catalog, offered_assets, search_batch
from vitascene.author.library import search
from vitascene.author.spatial_identity import template_categories
from vitascene.forms import PARAMETRIC
from vitascene.geometry import build


def furniture(name, size, turn=0):
    return dict(id="item", role="furniture", items=[[name, 1, 2, 0.5, *size, turn]])


class FurnitureLibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = Catalog.load()

    def test_specialized_chairs_and_office_storage(self):
        for term in ("living room chair", "armchair"):
            self.assertTrue(self.catalog.search(term)[0]["name"].startswith("lounge"))
        self.assertEqual(self.catalog.search("filing cabinet")[0]["name"], "officePedestal")

    def test_every_local_asset_is_discoverable_and_builds(self):
        meshes = {path.stem for path in BUNDLED_ASSETS.glob("*.glb")}
        self.assertEqual(len(meshes), 140)
        self.assertTrue((BUNDLED_ASSETS / "Kenney-License.txt").is_file())
        self.assertEqual(set(self.catalog), meshes | PARAMETRIC)
        self.assertEqual(self.catalog, inventory(BUNDLED_ASSETS))
        for name, size in self.catalog.items():
            with self.subTest(name=name):
                hit = self.catalog.search(name, limit=1)[0]
                self.assertEqual(hit["name"], name)
                self.assertEqual(hit["size"], size)
                self.assertEqual(hit["parametric"], name in PARAMETRIC)
                self.assertIn(hit["anchor_category"], template_categories(name))
                mesh = build(dict(objects=[furniture(name, size)]), BUNDLED_ASSETS)
                self.assertGreater(len(mesh.xyz), 0)
                self.assertTrue(np.isfinite(mesh.xyz).all())
                if name in meshes:
                    self.assertEqual(mesh.parts[0]["catalog"]["license"], "CC0-1.0")
                    np.testing.assert_allclose(np.ptp(mesh.xyz, axis=(0, 1)), size, atol=1e-5)

    def test_local_dimensions_and_quarter_turns(self):
        hit = self.catalog.combined("bedDouble", size=[1.5, 2, 0.7])[0]
        self.assertEqual(hit["anchor_category"], "bed")
        self.assertEqual(hit["directions_by_turn"], ["-Y", "+X", "+Y", "-X"])
        self.assertEqual(self.catalog.axes["stairs"]["native"], "+X")
        group = furniture(hit["name"], [1.5, 2, 0.7], turn=1)
        mesh = build(dict(objects=[group]), BUNDLED_ASSETS)
        np.testing.assert_allclose(mesh.xyz.min(axis=(0, 1)), [0, 1.25, 0.5], atol=1e-6)
        np.testing.assert_allclose(mesh.xyz.max(axis=(0, 1)), [2, 2.75, 1.2], atol=1e-6)

    def test_purpose_specific_bounded_matches(self):
        for query, category in (
            ("TV cabinet", "console"),
            ("wall mounted TV", "tv"),
            ("monitor", "screen"),
            ("washing machine", "washer"),
            ("办公桌", "desk"),
            ("冰箱", "fridge"),
            ("wardrobe", "storage"),
        ):
            with self.subTest(query=query):
                hits = search(self.catalog, query, limit=2)
                self.assertTrue(0 < len(hits) <= 2)
                self.assertEqual({hit["anchor_category"] for hit in hits}, {category})
        self.assertEqual(self.catalog.search("wall clock"), [])
        self.assertEqual(self.catalog.search("blue"), [])
        self.assertNotIn("bedDouble", self.catalog.guide())
        with self.assertRaises(ValueError):
            self.catalog.search("chair", limit=len(self.catalog))

    def test_mount_filter_and_support_warning(self):
        self.assertEqual(self.catalog.search("bedDouble", mounting="wall"), [])
        for query, mount in (("TV", "wall"), ("table lamp", "tabletop"), ("ceiling fan", "ceiling")):
            hits = self.catalog.search(query, mounting=mount)
            self.assertTrue(hits)
            self.assertEqual({hit["mounting"] for hit in hits}, {mount})
        self.assertTrue(self.catalog.search("chair", mounting="surface"))
        scene = dict(objects=[furniture("lampSquareCeiling", [0.2, 0.2, 0.2])])
        self.assertEqual(mount_warnings(scene, BUNDLED_ASSETS)[0]["mount"], "ceiling")
        scene["objects"].append(dict(role="ceiling", boxes=[[0, 0, 0.7, 4, 4, 0.9]]))
        self.assertEqual(mount_warnings(scene, BUNDLED_ASSETS), [])

    def test_batch_isolates_bad_queries_and_partial_extents(self):
        requests = [
            {"query": "bed", "size": [1.6, 2, 0.8]},
            {"query": "desk", "size": [1, False, 0.8]},
            {"query": "whiteboardMobile", "size": [1.4, 0.03, 1.5]},
            {"query": "office chair"},
        ]
        rows = search_batch(self.catalog, requests)["results"]
        json.dumps(rows, allow_nan=False)
        self.assertEqual([r["query"] for r in rows], [q["query"] for q in requests])
        self.assertIn("bedDouble", offered_assets(rows[0]))
        self.assertIn("error", rows[1])
        self.assertFalse(offered_assets(rows[1]))
        self.assertEqual(rows[2]["matches"], [])
        self.assertIn("whiteboardMobile", offered_assets(rows[2]))
        self.assertIn("officeChairMesh", offered_assets(rows[3]))

    def test_invalid_paths_and_malformed_meshes_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for path in [folder / "absent", folder]:
                with self.assertRaises(ValueError):
                    Catalog.load(path)
            (folder / "broken.glb").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                Catalog.load(folder)
            (folder / "broken.glb").rename(folder / "paramChairDining.glb")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                Catalog.load(folder)

    def test_custom_meshes_do_not_inherit_kit_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(BUNDLED_ASSETS / "chair.glb", folder / "customSeat.glb")
            (folder / "facing.json").write_text('{"customSeat":{"kind":"chair","front":1}}')
            catalog = Catalog.load(folder)
            self.assertEqual(manifest(folder), {})
            self.assertNotIn("chair", catalog)
            self.assertEqual(catalog.axes["customSeat"]["native"], "+X")
            self.assertEqual(catalog["customSeat"], self.catalog["chair"])
