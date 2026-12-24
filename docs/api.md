# Chat Completions API

VbotScene sends JSON to a standard HTTPS Chat Completions endpoint with an `Authorization: Bearer <API_KEY>` header. Choose a model that accepts JPEG images and native function calls. The client has no default host, model or credential.

## Run with your provider

With a key in `DEEPSEEK_API_KEY` and a prepared scan, the following command uses the [official DeepSeek endpoint](https://api-docs.deepseek.com/). Replace the three connection options for another compatible provider. Only run a build when you can share the selected photos, geometry summaries, asset matches and tool previews with that provider. Requests may incur charges.

```sh
vbotscene build --scan work/scan --output work/result \
  --base-url https://api.deepseek.com \
  --model deepseek-flash --api-key-env DEEPSEEK_API_KEY \
  --send-images --max-requests 34
```

| Option | Meaning |
| --- | --- |
| `--base-url` | Service root including any required path, such as `https://example.invalid/v1`. VbotScene appends `/chat/completions` once. |
| `--model` | Model ID accepted by the endpoint. A provider alias can change. Use a pinned ID for reproducibility when available. |
| `--api-key-env` | Name of the environment variable holding the token. Only the HTTP authorization header receives the token. |

## Optional HTTP check

This example sends a text-only request that may incur a charge. It checks the URL, model name and authentication. A successful reply does not establish support for image inputs or multiple tool turns.

```sh
curl --fail-with-body https://api.deepseek.com/chat/completions \
  -H "Authorization: Bearer ${DEEPSEEK_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"Reply with OK."}],"stream":false}'
```

## Tool calls during a build

The actual build sends a non-streaming `POST`. A simplified request for one tool follows. Image parts use `{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,…"}}` in the user message's content array. The client supplies the encoded images and tool schemas.

```json
{
  "model": "deepseek-flash",
  "stream": false,
  "max_tokens": 8192,
  "messages": [{"role": "user", "content": "Inspect frame 2."}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "inspect_structure",
      "description": "Inspect selected frames.",
      "parameters": {
        "type": "object",
        "properties": {"frames": {"type": "array", "items": {"type": "integer"}}},
        "required": ["frames"]
      }
    }
  }]
}
```

The service returns HTTP 200 with a JSON object. Each tool call has its own ID.

```json
{
  "choices": [{
    "finish_reason": "tool_calls",
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_1",
        "type": "function",
        "function": {
          "name": "inspect_structure",
          "arguments": "{\"frames\":[2]}"
        }
      }]
    }
  }],
  "usage": {"prompt_tokens": 1200, "completion_tokens": 32}
}
```

VbotScene appends the assistant tool calls followed by one result for each call ID. For example, the result for `call_1` can look like this.

```json
{"role":"tool","tool_call_id":"call_1","content":"{\"ok\":true}"}
```

For [DeepSeek thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/), accepted assistant tool turns retain the provider's `reasoning_content` in memory for subsequent requests in that conversation. VbotScene omits the field when the provider omits it. The field is excluded from usage logs and exports. A discarded or truncated batch adds no assistant turn.

## Optional local configuration

For repeated runs, copy [api.example.toml](../api.example.toml) to `api.toml` and pass `--config api.toml`. Choose either `base_url` or a full `endpoint` path. Keep the token outside the TOML file.

```toml
[api]
base_url = "https://api.deepseek.com"
model = "deepseek-flash"
```

Explicit CLI values take precedence over environment variables and then TOML settings. `VBOTSCENE_API_URL` remains a **complete** endpoint URL, and `VBOTSCENE_MODEL` supplies the model ID. With no `--api-key-env`, set exactly one of `VBOTSCENE_API_KEY` or `VBOTSCENE_API_KEY_FILE`. The latter points to a private file containing a single ASCII token. A trailing newline is fine.

The optional `[api]` settings `max_tokens` and `timeout` default to 131072 output tokens per response and 1500 seconds per blocking socket operation. Reduce the token cap if your service requires it. Small tasks can request fewer tokens. The client rejects embedded credentials, query strings and fragments and does not follow redirects.

To check the local configuration without sending a request, run the following with the sample TOML and your environment variable set.

```sh
python -c 'from vbotscene.author.client import configured; print(configured("api.toml", api_key_env="DEEPSEEK_API_KEY").model)'
```

## Validation and retries

Only the first choice is used. Each call needs a distinct ID and a JSON object encoded as a string in `arguments`. Plain text cannot trigger an edit. Optional numeric usage counts are recorded when available.

**Batch validation** checks the response and each encoded arguments object before dispatch. Every call must have `type: "function"`. Duplicate JSON keys, non-finite numbers (including overflow), malformed call syntax or truncation invalidate the whole batch. No calls from that batch enter the conversation history or run.

**Per-call validation** then checks each tool’s parameters against its schema and the current scene. A syntactically valid batch can contain a rejected edit alongside successful queries. A parameter error does not roll back earlier accepted actions.

The scene runner controls retries. Every HTTP attempt, including an error or retry, consumes one unit of the request budget. The Python client defaults to 34 attempts per instance and a 16 MiB response limit. HTTP errors report the status code and omit the response body.
