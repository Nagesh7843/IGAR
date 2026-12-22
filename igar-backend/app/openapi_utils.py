"""OpenAPI 3.x schema resolution, sample request-body generation, and response value validation."""

from __future__ import annotations

from typing import Any


def resolve_schema(spec: dict[str, Any], schema: dict[str, Any] | None, depth: int = 0) -> dict[str, Any]:
    """Recursively dereference $ref, allOf, and nested properties/items into a standalone schema."""
    if not schema or depth > 10:
        return {}

    if "$ref" in schema:
        ref = str(schema["$ref"])
        if ref.startswith("#/"):
            cur: Any = spec
            for part in ref[2:].split("/"):
                if isinstance(cur, dict):
                    cur = cur.get(part)
                else:
                    cur = None
                    break
            if isinstance(cur, dict):
                return resolve_schema(spec, cur, depth + 1)
        return {}

    if "allOf" in schema and isinstance(schema["allOf"], list):
        merged: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
        for sub in schema["allOf"]:
            resolved_sub = resolve_schema(spec, sub, depth + 1)
            merged["properties"].update(resolved_sub.get("properties", {}))
            merged["required"].extend(resolved_sub.get("required", []))
        return merged

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        non_null = [s for s in schema["anyOf"] if s.get("type") != "null"]
        if non_null:
            return resolve_schema(spec, non_null[0], depth + 1)

    out = dict(schema)
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {
            k: resolve_schema(spec, v, depth + 1) for k, v in out["properties"].items()
        }
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = resolve_schema(spec, out["items"], depth + 1)
    return out


def generate_sample_from_schema(spec: dict[str, Any], schema: dict[str, Any] | None) -> Any:
    """Synthesize a valid JSON sample payload from an OpenAPI 3.x schema."""
    resolved = resolve_schema(spec, schema)
    if not resolved:
        return {}
    if "example" in resolved:
        return resolved["example"]
    if "default" in resolved:
        return resolved["default"]
    if "enum" in resolved and isinstance(resolved["enum"], list) and resolved["enum"]:
        return resolved["enum"][0]

    stype = resolved.get("type")
    if stype == "object" or "properties" in resolved:
        props = resolved.get("properties", {})
        return {k: generate_sample_from_schema(spec, v) for k, v in props.items()}
    if stype == "array":
        item_schema = resolved.get("items", {})
        return [generate_sample_from_schema(spec, item_schema)] if item_schema else []
    if stype == "integer":
        low = resolved.get("minimum", 1)
        if "exclusiveMinimum" in resolved:
            ex = resolved["exclusiveMinimum"]
            low = (ex + 1) if isinstance(ex, (int, float)) else 1
        return max(1, int(low))
    if stype == "number":
        low = resolved.get("minimum", 1.0)
        if "exclusiveMinimum" in resolved and isinstance(resolved["exclusiveMinimum"], (int, float)):
            low = resolved["exclusiveMinimum"] + 0.5
        return float(max(1.0, float(low)))
    if stype == "boolean":
        return True
    if stype == "string":
        fmt = resolved.get("format", "")
        if fmt == "uuid":
            return "00000000-0000-0000-0000-000000000001"
        if fmt == "email":
            return "probe@example.local"
        if fmt == "date-time":
            return "2026-01-01T00:00:00Z"
        min_len = int(resolved.get("minLength", 1))
        base = "sample-item"
        return base if len(base) >= min_len else base.ljust(min_len, "x")
    return {}


def extract_operation_schemas(spec: dict[str, Any], op_obj: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Extract (sample_request_body, resolved_success_response_schema) for an OpenAPI operation."""
    sample_body: Any = None
    req_body = op_obj.get("requestBody", {})
    if isinstance(req_body, dict):
        content = req_body.get("content", {})
        json_media = content.get("application/json", {}) if isinstance(content, dict) else {}
        if isinstance(json_media, dict):
            if "example" in json_media:
                sample_body = json_media["example"]
            elif "schema" in json_media:
                sample_body = generate_sample_from_schema(spec, json_media["schema"])

    resp_schema: dict[str, Any] = {}
    responses = op_obj.get("responses", {})
    if isinstance(responses, dict):
        for code in ("200", "201"):
            resp_obj = responses.get(code)
            if isinstance(resp_obj, dict):
                content = resp_obj.get("content", {})
                json_media = content.get("application/json", {}) if isinstance(content, dict) else {}
                if isinstance(json_media, dict) and isinstance(json_media.get("schema"), dict):
                    resp_schema = resolve_schema(spec, json_media["schema"])
                    break
    return sample_body, resp_schema


def validate_json_against_schema(payload: Any, schema: dict[str, Any] | None, path: str = "$") -> list[str]:
    """Validate JSON response payload against OpenAPI schema types, required keys, and value rules."""
    if not schema:
        return []
    errors: list[str] = []
    stype = schema.get("type")

    if "enum" in schema and isinstance(schema["enum"], list):
        if payload not in schema["enum"]:
            errors.append(f"{path}: value {payload!r} not in enum {schema['enum']}")

    if stype == "array":
        if not isinstance(payload, list):
            errors.append(f"{path}: expected array, got {type(payload).__name__}")
            return errors
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(payload):
                errors.extend(validate_json_against_schema(item, item_schema, f"{path}[{idx}]"))
        return errors

    if stype == "object" or "properties" in schema:
        if not isinstance(payload, dict):
            errors.append(f"{path}: expected object, got {type(payload).__name__}")
            return errors
        for req_key in schema.get("required", []):
            if req_key not in payload:
                errors.append(f"{path}.{req_key}: missing required field")
        props = schema.get("properties", {})
        if isinstance(props, dict):
            for key, prop_schema in props.items():
                if key in payload and isinstance(prop_schema, dict):
                    errors.extend(validate_json_against_schema(payload[key], prop_schema, f"{path}.{key}"))
        return errors

    if stype == "integer":
        if isinstance(payload, bool) or not isinstance(payload, int):
            errors.append(f"{path}: expected integer, got {type(payload).__name__}")
            return errors
    elif stype == "number":
        if isinstance(payload, bool) or not isinstance(payload, (int, float)):
            errors.append(f"{path}: expected number, got {type(payload).__name__}")
            return errors
    elif stype == "string":
        if not isinstance(payload, str):
            errors.append(f"{path}: expected string, got {type(payload).__name__}")
            return errors
        if "minLength" in schema and len(payload) < int(schema["minLength"]):
            errors.append(f"{path}: length {len(payload)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(payload) > int(schema["maxLength"]):
            errors.append(f"{path}: length {len(payload)} > maxLength {schema['maxLength']}")
    elif stype == "boolean":
        if not isinstance(payload, bool):
            errors.append(f"{path}: expected boolean, got {type(payload).__name__}")
            return errors

    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        if "minimum" in schema and payload < schema["minimum"]:
            errors.append(f"{path}: value {payload} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema:
            ex = schema["exclusiveMinimum"]
            if isinstance(ex, (int, float)) and payload <= ex:
                errors.append(f"{path}: value {payload} <= exclusiveMinimum {ex}")
        if "maximum" in schema and payload > schema["maximum"]:
            errors.append(f"{path}: value {payload} > maximum {schema['maximum']}")
        if "exclusiveMaximum" in schema:
            ex_max = schema["exclusiveMaximum"]
            if isinstance(ex_max, (int, float)) and payload >= ex_max:
                errors.append(f"{path}: value {payload} >= exclusiveMaximum {ex_max}")

    return errors
