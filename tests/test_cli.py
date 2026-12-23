"""Public command and export guarantees that must hold without any API access."""

import io
import json
import struct
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest

from vitascene.author import photo_inventory
from vitascene.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/studio.json"


def test_compile_studio_and_reject_overwrite(tmp_path):
    out = tmp_path / "studio"
    args = ["compile", str(EXAMPLE), "--output", str(out)]
    with patch("vitascene.author.client.HTTPSConnection") as connect:
        with redirect_stdout(io.StringIO()) as stdout:
            main(args)
        assert json.loads(stdout.getvalue())["components"] > 0
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 1
        connect.assert_not_called()

    for name in ("full.glb", "low.glb"):
        data = (out / name).read_bytes()
        magic, version, length, size, chunk = struct.unpack_from("<4sIII4s", data)
        assert (magic, version, length, chunk) == (b"glTF", 2, len(data), b"JSON")
        doc = json.loads(data[20 : 20 + size])
        assert doc["asset"]["generator"] == "VitaScene"
        assert {"wall", "floor", "furniture"} <= {node["extras"]["role"] for node in doc["nodes"]}
        assert any("normalTexture" in mat for mat in doc["materials"])
        assert all("uri" not in image for image in doc["images"])
    assert (out / "plan.svg").is_file()
    assert json.loads((out / "rooms.json").read_bytes())["levels"]


def test_build_requires_explicit_image_sharing_flag(tmp_path):
    with patch("vitascene.author.client.configured") as connect:
        with redirect_stderr(io.StringIO()) as stderr, pytest.raises(SystemExit) as error:
            main(["build", "--scan", str(tmp_path), "--output", str(tmp_path / "result")])
    assert error.value.code == 2
    assert "--send-images" in stderr.getvalue()
    connect.assert_not_called()


def test_photo_id_and_pixel_bounds_are_independent():
    _, tools = photo_inventory.request([1205], lambda _: b"test")
    props = tools[0]["function"]["parameters"]["properties"]
    schema = props["items"]["items"]["properties"]["boxes"]["items"]
    assert schema["items"]["maximum"] >= 1205
    for right_edge, expected in ((1000, True), (1001, False)):
        item = {"uid": "sofa", "category": "sofa", "boxes": [[1205, 0, 0, right_edge, 200]]}
        call = {"function": {"name": "observe_room", "arguments": json.dumps({"items": [item]})}}
        items, _, _ = photo_inventory.parse([call], {1205})
        assert ("sofa" in items) == expected
