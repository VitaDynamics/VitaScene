"""All chat requests in these tests terminate in a local mock."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from vbotscene.author import client
from vbotscene.author.draft_recovery import RequestBudgetExhausted
from vbotscene.author.output_budget import assistant_turn, checked_calls, completion_payload

ENDPOINT = "https://example.invalid/v1/chat/completions"
MODEL = "vision-tools"
CALL = {
    "id": "A",
    "type": "function",
    "function": {"name": "inspect_structure", "arguments": '{"frames":[2]}'},
}


def tool(name):
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object"}},
    }


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.key = uuid4().hex
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.connection = self.enterContext(patch.object(client, "HTTPSConnection"))
        self.conn = self.connection.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = json.dumps(
            {
                "choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [CALL]}}],
                "usage": {
                    "prompt_tokens": 70,
                    "completion_tokens": 6,
                    "prompt_tokens_details": {"cached_tokens": 13},
                },
            }
        ).encode()
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg = self.tmp / "api.toml"
        self.cfg.write_text(
            f'[api]\nendpoint = "{ENDPOINT}"\nmodel = "{MODEL}"\ntimeout = 85\nmax_tokens = 4096\n'
        )

    def test_file_config_and_key_are_local_until_invocation(self):
        key_file = self.tmp / "key"
        key_file.write_text(self.key + "\n")
        os.environ["VBOTSCENE_API_KEY_FILE"] = str(key_file)
        complete = client.configured(self.cfg, request_limit=1)
        self.assertEqual(complete.model, MODEL)
        self.assertEqual(complete.request_limit, 1)
        self.connection.assert_not_called()
        tools = [tool("inspect_structure")]
        result = complete([], tools)
        self.assertEqual(result, [CALL])
        self.assertEqual(result.receipt["cached_tokens"], 13)
        self.assertEqual(result.receipt["total_tokens"], 76)
        self.connection.assert_called_once_with("example.invalid", None, timeout=85)
        method, path, body = self.conn.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        headers = self.conn.request.call_args.kwargs["headers"]
        self.assertEqual(headers["Authorization"], "Bearer " + self.key)
        self.assertEqual(
            json.loads(body),
            {
                "model": MODEL,
                "messages": [],
                "tools": tools,
                "stream": False,
                "max_tokens": 4096,
            },
        )
        self.conn.close.assert_called_once()
        with self.assertRaises(RequestBudgetExhausted):
            complete([], tools)
        self.assertEqual(self.conn.request.call_count, 1)

    def test_environment_alone_and_with_file(self):
        os.environ.update(
            VBOTSCENE_API_KEY=self.key,
            VBOTSCENE_API_URL="https://test.invalid/chat",
            VBOTSCENE_MODEL="custom",
        )
        for path in (None, self.cfg):
            complete = client.configured(path)
            self.assertEqual(complete.model, "custom")
            complete([], [])
            self.assertEqual(self.connection.call_args.args[0], "test.invalid")
            self.assertEqual(self.conn.request.call_args.args[1], "/chat")

    def test_base_url_model_and_explicit_key_source(self):
        os.environ.update(
            TEST_MODEL_KEY=self.key,
            VBOTSCENE_API_KEY="unused",
            VBOTSCENE_API_URL=ENDPOINT,
            VBOTSCENE_MODEL="unused-model",
        )
        for prefix, path in (
            ("", "/chat/completions"),
            ("/v1/", "/v1/chat/completions"),
            ("/gateway/v1/chat/completions", "/gateway/v1/chat/completions"),
        ):
            complete = client.configured(
                self.cfg,
                base_url="https://model.invalid" + prefix,
                model=MODEL,
                api_key_env="TEST_MODEL_KEY",
            )
            calls = complete([], [tool("inspect_structure")])
            self.assertEqual(
                assistant_turn(calls), dict(role="assistant", content=None, tool_calls=[CALL])
            )
            method, route, payload = self.conn.request.call_args.args
            self.assertEqual((method, route), ("POST", path))
            self.assertEqual(json.loads(payload)["model"], MODEL)
            self.assertNotIn(self.key.encode(), payload)
            self.assertEqual(self.connection.call_args.args[0], "model.invalid")
            headers = self.conn.request.call_args.kwargs["headers"]
            self.assertEqual(headers["Authorization"], "Bearer " + self.key)
            self.assertEqual(headers["Content-Type"], "application/json")

    def test_toml_base_url_and_bad_overrides(self):
        os.environ["VBOTSCENE_API_KEY"] = self.key
        self.cfg.write_text(f'[api]\nbase_url = "https://model.invalid/v1"\nmodel = "{MODEL}"\n')
        client.configured(self.cfg)([], [])
        self.assertEqual(self.conn.request.call_args.args[1], "/v1/chat/completions")
        for opts in (dict(api_key_env="ABSENT_KEY"), dict(base_url="http://unsafe.invalid")):
            with self.assertRaises(ValueError):
                client.configured(self.cfg, **opts)
        self.cfg.write_text(self.cfg.read_text() + f'endpoint = "{ENDPOINT}"\n')
        with self.assertRaises(ValueError):
            client.configured(self.cfg)
        self.assertEqual(self.conn.request.call_count, 1)

    def test_tool_history_stays_in_memory_and_discards_truncations(self):
        send = client.transport(ENDPOINT, self.key, MODEL)
        calls = [CALL, dict(CALL, id="B")]
        message = dict(role="assistant", content=None, tool_calls=calls, reasoning_content="test-field")
        history = [dict(role="user", content="Check the layout")]
        for finish in ("length", "tool_calls"):
            choice = dict(message=message, finish_reason=finish)
            self.response.read.return_value = json.dumps({"choices": [choice]}).encode()
            result = send(history, [tool("inspect_structure")])
            self.assertNotIn("test-field", json.dumps(result.receipt))
            self.assertNotIn("test-field", json.dumps(result))
            if finish == "length":
                self.assertFalse(result.history_fields)
                self.assertFalse(result)
                continue
            history.append(assistant_turn(result))
            history.extend(dict(role="tool", tool_call_id=c["id"], content="{}") for c in result)
        send(history, [tool("inspect_structure")])
        submitted = json.loads(self.conn.request.call_args.args[2])["messages"]
        self.assertEqual(submitted[1], message)
        self.assertEqual([row["tool_call_id"] for row in submitted[2:]], ["A", "B"])
        self.assertNotIn("reasoning_content", assistant_turn([CALL]))

    def test_missing_and_ambiguous_credentials_fail_before_network(self):
        with self.assertRaises(ValueError):
            client.configured(self.cfg)
        os.environ.update(VBOTSCENE_API_KEY=self.key, VBOTSCENE_API_KEY_FILE="unused")
        with self.assertRaises(ValueError):
            client.configured(self.cfg)
        self.connection.assert_not_called()

    def test_config_does_not_accept_secrets_or_unknown_fields(self):
        for text in (
            "[wrong]",
            '[api]\napi_key = "unused"',
            "[api]\nmax_token = 8",
            "[api",
        ):
            self.cfg.write_text(text)
            with self.assertRaises(ValueError):
                client.configured(self.cfg)
        self.connection.assert_not_called()

    def test_invalid_endpoints_and_limits(self):
        for url in (
            "http://example.invalid/api",
            "https://example.invalid",
            ENDPOINT + "?key=1",
            ENDPOINT + "#tag",
            "https://user@example.invalid/api",
            "https://example.invalid:bad/api",
            ENDPOINT + "/\n",
            ENDPOINT + "/" + self.key,
        ):
            with self.assertRaises(ValueError):
                client.transport(url, self.key, MODEL)
        for limits in (
            {"timeout": float("nan")},
            {"max_tokens": False},
            {"request_limit": 0},
        ):
            with self.assertRaises(ValueError):
                client.transport(ENDPOINT, self.key, MODEL, **limits)
        self.connection.assert_not_called()

    def test_secrets_are_rejected_in_request_and_reply(self):
        send = client.transport(ENDPOINT, self.key, MODEL, request_limit=1)
        with self.assertRaisesRegex(RuntimeError, "credential"):
            send([{"content": self.key}], [])
        self.connection.assert_not_called()
        self.response.read.return_value = ('{"echo":"' + self.key + '"}').encode()
        with self.assertRaisesRegex(RuntimeError, "credential"):
            send([], [])
        self.conn.close.assert_called_once()

    def test_bounded_response_and_malformed_envelope(self):
        send = client.transport(ENDPOINT, self.key, MODEL)
        with patch.object(client, "RESPONSE_LIMIT", 64):
            self.response.read.return_value = b"x" * 65
            with self.assertRaisesRegex(RuntimeError, "byte limit"):
                send([], [])
            self.response.read.assert_called_once_with(65)
        for bad in (b"{}", b"[]", b"not json", b'{"choices":[]}'):
            self.response.read.return_value = bad
            with self.assertRaisesRegex(RuntimeError, "Invalid chat response"):
                send([], [])

    def test_duplicate_keys_and_nonfinite_values_in_response_are_rejected(self):
        send = client.transport(ENDPOINT, self.key, MODEL)
        for extra in ('"count":1,"count":2', '"count":1e999', '"count":NaN'):
            self.response.read.return_value = (
                '{"choices":[{"finish_reason":"stop"}],"usage":{' + extra + "}}"
            ).encode()
            with self.assertRaisesRegex(RuntimeError, "Invalid chat response"):
                send([], [])

    def test_one_invalid_call_discards_the_entire_batch_before_dispatch(self):
        send = client.transport(ENDPOINT, self.key, MODEL)
        for bad in [
            {"id": "B", "function": CALL["function"]},
            *[
                dict(CALL, id="B", function={"name": "inspect_structure", "arguments": arguments})
                for arguments in (
                    '{"x":NaN}',
                    '{"x":Infinity}',
                    '{"x":-Infinity}',
                    '{"x":[1e999]}',
                    '{"x":1,"x":2}',
                    '{"x":[{"y":0,"y":1}]}',
                )
            ],
        ]:
            choice = {"message": {"tool_calls": [CALL, bad]}}
            for finish, error in (("tool_calls", "incomplete_batch"), ("length", "length")):
                with self.subTest(call=bad, finish=finish):
                    choice["finish_reason"] = finish
                    self.response.read.return_value = json.dumps({"choices": [choice]}).encode()
                    result = send([], [])
                    self.assertEqual(result, [])
                    self.assertEqual(result.receipt["output_error"], error)
                    self.assertEqual(result.receipt["discarded_calls"], 2)

    def test_http_errors_spend_budget_but_do_not_expose_bodies_or_follow_redirects(
        self,
    ):
        complete = client.transport(ENDPOINT, self.key, MODEL, request_limit=2)
        for status in (301, 503):
            self.response.status = status
            with self.assertRaisesRegex(RuntimeError, f"^Model service returned HTTP {status}$"):
                complete([], [])
        with self.assertRaises(RequestBudgetExhausted):
            complete([], [])
        self.assertEqual(self.conn.close.call_count, 2)
        self.response.read.assert_not_called()


class ResponseTests(unittest.TestCase):
    def test_incomplete_and_duplicate_calls_are_discarded_as_a_batch(self):
        for bad in (
            CALL,
            dict(CALL, id=""),
            dict(CALL, id="B", type="unknown"),
            dict(CALL, id="B", function={"name": "query", "arguments": "{"}),
            dict(CALL, id="B", function={"name": "query", "arguments": "[]"}),
        ):
            result = checked_calls([CALL, bad], {"finish": "tool_calls"})
            self.assertEqual(result, [])
            self.assertEqual(result.receipt["output_error"], "incomplete_batch")
        result = checked_calls([CALL], {"finish": "length"})
        self.assertEqual(result, [])
        self.assertEqual(result.receipt["output_error"], "length")

    def test_dynamic_budgets_obey_user_cap(self):
        for name, n in (
            ("name_rooms", 8192),
            ("observe_room", 12288),
            ("identify_parts", 8192),
        ):
            tools = [tool(name)]
            self.assertEqual(completion_payload(MODEL, [], tools)["max_tokens"], n)
            override = completion_payload(MODEL, [], tools, max_tokens=1536)
            self.assertEqual(override["max_tokens"], 1536)
