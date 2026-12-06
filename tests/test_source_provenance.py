"""Keep old assessment evidence intact and reject unreviewed runtime changes."""

import ast
import hashlib
import json
from pathlib import Path

import pytest

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.source_provenance import COMPATIBILITY_POLICY, COMPATIBILITY_RECORD
from steel_energy_mlops.source_provenance import FROZEN_SOURCE_PREFIX, verify_assessment_sources

ROOT = Path(__file__).resolve().parents[1]
BRIDGES = {
    "data": {"parse_energy_record": "_parse_record"},
    "forecast_models": {"forecast_digest": "_digest"},
    "runtime": {"artifact_hashes": "_hashes", "require_matching_data": "_require_matching_data",
                "validate_seed_manifest": "_seed_manifest"},
    "forecast_runtime": {"load_forecast_seed": "_seed"},
}
ALLOWED_MODULES = set(BRIDGES) | {"forecast_context"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def transition():
    name = "src/steel_energy_mlops/data.py"
    original = b"def _parse_record(value):\n    return value\n"
    current = b"def _parse_record(value: object) -> object:\n    return value\nparse_energy_record = _parse_record\n"
    frozen = {name: sha(original)}
    record = {"format_version": 1, "policy": COMPATIBILITY_POLICY, "reference_commit": "a" * 40,
              "frozen_source_sha256": frozen, "runtime_source_sha256": {name: sha(current)}}
    payload = {name: current, FROZEN_SOURCE_PREFIX + name + ".txt": original,
               COMPATIBILITY_RECORD: json.dumps(record).encode()}
    return name, frozen, record, payload


def test_exact_source_needs_no_compatibility_claim():
    payload = {"source.py": b"original"}
    result = verify_assessment_sources(payload, {"source.py": sha(payload["source.py"])})
    assert result == {"assessment_source_compatibility": "exact-source-bytes", "assessment_source_commit": None,
                      "assessment_runtime_sources_identical": True, "assessment_changed_runtime_sources": []}


def test_reviewed_runtime_retains_the_original_assessment_source():
    name, frozen, _, payload = transition()
    result = verify_assessment_sources(payload, frozen)
    assert result["assessment_source_compatibility"] == COMPATIBILITY_POLICY
    assert result["assessment_source_commit"] == "a" * 40
    assert result["assessment_runtime_sources_identical"] is False
    assert result["assessment_changed_runtime_sources"] == [name]


@pytest.mark.parametrize("failure", [
    "current-missing", "current-tampered", "record-missing", "record-json", "record-list", "version-bool",
    "version", "policy", "commit", "frozen-map", "runtime-map", "snapshot-missing", "snapshot-tampered",
    "empty", "bad-digest",
])
def test_unreviewed_or_inconsistent_source_cannot_borrow_a_saved_score(failure):
    name, frozen, record, payload = transition()
    if failure == "current-missing":
        del payload[name]
    elif failure == "current-tampered":
        payload[name] += b"\n# An additional, unreviewed change.\n"
    elif failure == "record-missing":
        del payload[COMPATIBILITY_RECORD]
    elif failure == "record-json":
        payload[COMPATIBILITY_RECORD] = b"{"
    elif failure == "record-list":
        payload[COMPATIBILITY_RECORD] = b"[]"
    elif failure.startswith("snapshot-"):
        key = FROZEN_SOURCE_PREFIX + name + ".txt"
        if failure.endswith("missing"):
            del payload[key]
        else:
            payload[key] += b"changed"
    elif failure == "empty":
        frozen = {}
    elif failure == "bad-digest":
        frozen = {name: "not-a-hash"}
    else:
        key, value = {"version-bool": ("format_version", True), "version": ("format_version", 2),
                      "policy": ("policy", "unreviewed"), "commit": ("reference_commit", "wrong"),
                      "frozen-map": ("frozen_source_sha256", {}), "runtime-map": ("runtime_source_sha256", {})}[failure]
        record[key] = value
        payload[COMPATIBILITY_RECORD] = json.dumps(record).encode()
    with pytest.raises(DataValidationError, match="source identities are incompatible"):
        verify_assessment_sources(payload, frozen)


class TypeInterfaceView(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module == "typing":
            assert all(alias.name in {"Any", "TYPE_CHECKING", "cast"} and alias.asname is None
                       for alias in node.names)
            return None
        if node.module and node.module.startswith("steel_energy_mlops."):
            bridges = BRIDGES.get(node.module.rsplit(".", 1)[-1], {})
            for alias in node.names:
                if alias.name in bridges:
                    assert alias.asname == bridges[alias.name]
                    alias.name, alias.asname = bridges[alias.name], None
        return node

    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            assert not node.orelse
            return None
        return self.generic_visit(node)

    def visit_arg(self, node):
        assert not any(isinstance(item, (ast.Call, ast.NamedExpr)) for item in ast.walk(node.annotation or ast.Pass()))
        node.annotation = node.type_comment = None
        return node

    def visit_FunctionDef(self, node):
        assert not node.decorator_list
        assert not any(isinstance(item, (ast.Call, ast.NamedExpr)) for item in ast.walk(node.returns or ast.Pass()))
        node.returns = node.type_comment = None
        return self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "cast":
            assert len(node.args) == 2 and not node.keywords
            assert isinstance(node.args[0], ast.Constant) and node.args[0].value == "_HistoryFactory"
            assert isinstance(node.args[1], ast.Name) and node.args[1].id == "HistGradientBoostingRegressor"
            return self.visit(node.args[1])
        return self.generic_visit(node)


def executable_view(raw, module):
    tree = ast.parse(raw)
    body = []
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in BRIDGES.get(module, {})):
            assert isinstance(node.value, ast.Name) and node.value.id == BRIDGES[module][node.targets[0].id]
            continue
        if (module == "forecast_models" and isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id in {"FROZEN_HISTORY_PARAMETERS", "FROZEN_CALENDAR_PARAMETERS"}):
            node = ast.Assign(targets=[node.target], value=node.value)
        body.append(node)
    tree.body = body
    return ast.dump(TypeInterfaceView().visit(tree), include_attributes=False)


def test_current_assessed_algorithm_bodies_match_the_original_tag():
    protocol = json.loads((ROOT / "experiments/history_15min/final_protocol.json").read_text())
    record = json.loads((ROOT / COMPATIBILITY_RECORD).read_text())
    assert record["reference_commit"] == "7b4253aabef53dd52a0a64455e2100f2aaca147c"
    payload = {COMPATIBILITY_RECORD: (ROOT / COMPATIBILITY_RECORD).read_bytes()}
    for name, digest in protocol["source_sha256"].items():
        original_name = FROZEN_SOURCE_PREFIX + name + ".txt"
        original, current = (ROOT / original_name).read_bytes(), (ROOT / name).read_bytes()
        assert sha(original) == digest
        payload.update({name: current, original_name: original})
        if sha(current) != digest:
            module = Path(name).stem
            assert module in ALLOWED_MODULES
            assert executable_view(original, module) == executable_view(current, module), name
    result = verify_assessment_sources(payload, protocol["source_sha256"])
    assert result["assessment_runtime_sources_identical"] is False
    assert len(result["assessment_changed_runtime_sources"]) == 5


@pytest.mark.parametrize("mutation", ["body", "annotation-call", "export"])
def test_source_review_rejects_behavior_changes_disguised_as_type_updates(mutation):
    name, _, _, payload = transition()
    original = payload[FROZEN_SOURCE_PREFIX + name + ".txt"]
    current = payload[name]
    if mutation == "body":
        current = current.replace(b"return value", b"return value + 1")
        assert executable_view(original, "data") != executable_view(current, "data")
    else:
        current = current.replace(b"value: object", b"value: side_effect()") if mutation == "annotation-call" else (
            current.replace(b"parse_energy_record = _parse_record", b"parse_energy_record = other_function"))
        with pytest.raises(AssertionError):
            executable_view(current, "data")
