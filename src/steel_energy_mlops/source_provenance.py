"""Keep assessed source identity separate from an explicitly reviewed runtime revision."""

from collections.abc import Mapping
import hashlib
import json
import re
from typing import Any

from steel_energy_mlops.data import DataValidationError

COMPATIBILITY_RECORD = "experiments/history_15min/runtime_source_compatibility.json"
FROZEN_SOURCE_PREFIX = "experiments/history_15min/frozen_source/"
COMPATIBILITY_POLICY = "typing-public-interfaces-v1"


def verify_assessment_sources(payload: Mapping[str, bytes], frozen: Mapping[str, str]) -> dict[str, Any]:
    """Verify exact source bytes or the archived assessment plus approved runtime fingerprints.

    The compatibility record is versioned review evidence, not a new accuracy result.
    CI separately compares executable syntax for the declared typing/interface changes.
    """
    try:
        if not frozen or any(re.fullmatch(r"[0-9a-f]{64}", digest) is None for digest in frozen.values()):
            raise ValueError("Invalid frozen source hashes.")
        current = {name: hashlib.sha256(payload[name]).hexdigest() for name in frozen}
        changed = sorted(name for name, digest in current.items() if digest != frozen[name])
        if not changed:
            return {"assessment_source_compatibility": "exact-source-bytes",
                    "assessment_source_commit": None, "assessment_runtime_sources_identical": True,
                    "assessment_changed_runtime_sources": []}
        record = json.loads(payload[COMPATIBILITY_RECORD])
        if (not isinstance(record, dict) or type(record.get("format_version")) is not int
                or record["format_version"] != 1 or record.get("policy") != COMPATIBILITY_POLICY
                or re.fullmatch(r"[0-9a-f]{40}", str(record.get("reference_commit"))) is None
                or record.get("frozen_source_sha256") != dict(frozen)
                or record.get("runtime_source_sha256") != current):
            raise ValueError("Runtime source differs from the reviewed compatibility record.")
        for name, digest in frozen.items():
            original = payload[FROZEN_SOURCE_PREFIX + name + ".txt"]
            if hashlib.sha256(original).hexdigest() != digest:
                raise ValueError("Archived assessment source differs from the frozen protocol.")
        return {"assessment_source_compatibility": COMPATIBILITY_POLICY,
                "assessment_source_commit": record["reference_commit"],
                "assessment_runtime_sources_identical": False,
                "assessment_changed_runtime_sources": changed}
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise DataValidationError("The runtime and frozen assessment source identities are incompatible.") from error
