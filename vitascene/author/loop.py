"""Message parts for text, compact JSON and JPEG images."""

import base64
import json


def pack(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def image(buf):
    url = "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
    return dict(type="image_url", image_url=dict(url=url))


def text(content):
    return dict(type="text", text=content)
