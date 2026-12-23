"""Bound outgoing tool requests and validate each response before dispatch."""

import json
import math

MAX_TOKENS = 131_072


class TruncationLimit(RuntimeError):
    """The original envelope and its one replacement both hit the output budget."""


class DeadlineRetry(list):
    """A local envelope marker, never inferred from model or user text."""


def completion_payload(model, messages, tools, *, max_tokens=MAX_TOKENS):
    """Small, structured replies need less output space than a complete layout."""
    limit = max_tokens
    if len(tools) == 1:
        fn = tools[0]["function"]
        name = fn["name"]
        fields = fn.get("parameters", {}).get("properties", {})
        if name == "observe_room":
            count = fields.get("items", {}).get("maxItems", 64)
            limit = max(12_288, count * 192)
        elif name in {"identify_parts", "resolve_items"}:
            field = "answers" if name == "identify_parts" else "decisions"
            count = fields.get(field, {}).get("maxItems", 0)
            limit = max(8192, count * 448)
        elif name == "name_rooms":
            limit = 8192
    return {
        "model": model,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "max_tokens": min(max_tokens, limit),
    }


def _receipt(info):
    """Keep token counts only. Both flattened and nested usage records occur."""
    usage = info.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    record = {"max_tokens": info.get("max_tokens")}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        record[field] = usage.get(field)
    for key, field in (
        ("completion_tokens", "reasoning_tokens"),
        ("prompt_tokens", "cached_tokens"),
    ):
        details = usage.get(key + "_details")
        record[field] = usage.get(
            key + "_details." + field,
            details.get(field) if isinstance(details, dict) else None,
        )
    counts = {k: v for k, v in record.items() if type(v) is int and v >= 0}
    if "total_tokens" not in counts and {"prompt_tokens", "completion_tokens"} <= counts.keys():
        counts["total_tokens"] = counts["prompt_tokens"] + counts["completion_tokens"]
    return counts


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _finite_number(text):
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def strict_json(data):
    """Apply the same JSON rules to the response and each nested arguments string."""
    return json.loads(
        data,
        object_pairs_hook=_unique_object,
        parse_constant=_finite_number,
        parse_float=_finite_number,
    )


def _complete(call):
    if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
        return False
    if call.get("type") != "function":
        return False
    action = call.get("function")
    if not isinstance(action, dict) or not isinstance(action.get("name"), str) or not action["name"]:
        return False
    if not isinstance(action.get("arguments"), str):
        return False
    try:
        return isinstance(strict_json(action["arguments"]), dict)
    except (TypeError, ValueError, RecursionError):
        return False


class CheckedCalls(list):
    """Preserve the callback's list API, including an empty list on truncation."""

    def __init__(self, calls, receipt):
        super().__init__(calls)
        self.receipt = receipt
        self.history_fields = {}


def assistant_turn(calls):
    """Build the next in-memory tool turn, including any provider continuation fields."""
    message = {"role": "assistant", "content": None, "tool_calls": list(calls)}
    if isinstance(calls, CheckedCalls):
        message.update(calls.history_fields)
    return message


def checked_calls(calls, info):
    """Validate the whole envelope before dispatching or archiving even its first tool."""
    receipt = _receipt(info)
    finish = info.get("finish")
    if finish in ("length", "max_tokens", "max_output_tokens"):
        error = "length"
    elif finish not in ("stop", "tool_calls", "function_call"):
        error = "unexpected_finish"
    elif info.get("output_error") == "incomplete_batch":
        # The tape intentionally contains no partial calls. Preserve its failure on replay.
        error = "incomplete_batch"
    elif (
        not isinstance(calls, list)
        or not all(_complete(c) for c in calls)
        or len({call["id"] for call in calls}) != len(calls)
    ):
        error = "incomplete_batch"
    elif not calls:
        error = "empty"
    else:
        return CheckedCalls(calls, dict(receipt, finish=finish))
    discarded = info.get("discarded_calls", len(calls) if isinstance(calls, list) else 0)
    info.update(output_error=error, discarded_calls=discarded)
    if error == "unexpected_finish" and finish != "content_filter":
        finish = "other"
    receipt.update(output_error=error, discarded_calls=discarded, finish=finish)
    return CheckedCalls([], receipt)


def retry_hint(budget, attempt, reason):
    """Narrow the next action, never the scope of the completed room or its checks."""
    budget["batch_size"] = 4 if attempt == 1 else 1
    if budget.get("phase") == "outline":
        budget["batch_size"] = 1
        task = "Send sketch_home only. Keep all major items, use short phrases and defer exact geometry."
        if attempt == 2:
            task += " Use one frame per item and give only relative footprints. Skip optional prose."
    elif budget.get("accepted"):
        budget["batch_size"] = 1
        task = "Use one tool. Keep the accepted base and edit locally for revisions."
    else:
        task = "Resolve one pending evidence group, or send the whole supported draft in one submit."
    return (
        f"Response discarded ({reason}). No actions applied. Use only complete native calls. "
        f"Do not continue partial JSON. {task} Limit the next response to {budget['batch_size']} "
        "calls or fewer, with no explanatory text."
    )
