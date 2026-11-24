"""Unit tests for constraint specification and journal YAML configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from privci_j.constraints import (
    CISpec,
    load_constraints,
    load_dataset_specs,
    load_journal_config,
    validate_constraints,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
JOURNAL_CFG_DIR = REPO_ROOT / "config" / "journal"


def test_load_journal_configs_and_validate_against_domains() -> None:
    base_cfg = load_journal_config(JOURNAL_CFG_DIR / "base.yaml")
    fast_cfg = load_journal_config(JOURNAL_CFG_DIR / "fast.yaml")

    assert set(base_cfg["datasets"].keys()) == {"adult", "compas", "dutch", "german", "law"}
    assert base_cfg["experiment"]["eps"] == [0.1, 0.5, 1.0, 5.0, 10.0]
    assert len(base_cfg["experiment"]["seeds"]) == 10
    assert len(base_cfg["experiment"]["folds"]) == 5

    assert fast_cfg["experiment"]["datasets"] == ["adult", "compas"]
    assert len(fast_cfg["experiment"]["eps"]) == 2
    assert len(fast_cfg["experiment"]["seeds"]) == 3
    assert len(fast_cfg["experiment"]["folds"]) == 1

    domain_map = {}
    for ds_name in ("adult", "compas", "dutch", "german", "law"):
        dom_path = REPO_ROOT / "data" / ds_name / "domain.json"
        if dom_path.exists():
            with dom_path.open("r", encoding="utf-8") as f:
                domain_map[ds_name] = list(json.load(f).keys())

    specs = load_dataset_specs(base_cfg, domain_map=domain_map)
    assert set(specs.keys()) == {"adult", "compas", "dutch", "german", "law"}

    # COMPAS has empty admissible set Z = ()
    compas_c = load_constraints(
        base_cfg, "compas", domain_attrs=domain_map.get("compas")
    )
    assert len(compas_c) == 1
    assert compas_c[0].X == ("race",)
    assert compas_c[0].Y == ("is_recid",)
    assert compas_c[0].Z == ()
    assert set(compas_c[0].free_attrs(domain_map["compas"])) == {
        "c_charge_degree",
        "age_cat",
        "priors_count",
    }

    # Adult free_attrs check
    adult_c = load_constraints(
        base_cfg, "adult", domain_attrs=domain_map.get("adult")
    )
    assert adult_c[0].free_attrs(domain_map["adult"]) == ("marital-status", "age")


def test_cispec_validation_failures() -> None:
    domain = ["S", "O", "A", "W"]

    # Empty endpoints
    with pytest.raises(ValueError, match="X must be non-empty"):
        CISpec(name="c", X=[], Y=["O"], Z=["A"])
    with pytest.raises(ValueError, match="Y must be non-empty"):
        CISpec(name="c", X=["S"], Y=[], Z=["A"])

    # Empty name
    with pytest.raises(ValueError, match="name"):
        CISpec(name="  ", X=["S"], Y=["O"], Z=["A"])

    # Bare string rejected instead of splitting characters
    with pytest.raises(TypeError, match="bare string"):
        CISpec(name="c", X="SO", Y=["A"], Z=[])  # type: ignore[arg-type]

    # Duplicate attributes within a set
    with pytest.raises(ValueError, match="duplicate"):
        CISpec(name="c", X=["S", "S"], Y=["O"], Z=["A"])

    # Overlapping sets
    with pytest.raises(ValueError, match="disjoint"):
        CISpec(name="c", X=["S"], Y=["S"], Z=["A"])
    with pytest.raises(ValueError, match="disjoint"):
        CISpec(name="c", X=["S"], Y=["O"], Z=["S"])
    with pytest.raises(ValueError, match="disjoint"):
        CISpec(name="c", X=["S"], Y=["O"], Z=["O"])

    # Unknown attributes
    c_unknown = CISpec(name="c", X=["S"], Y=["MISSING"], Z=["A"])
    with pytest.raises(ValueError, match="unknown attribute"):
        c_unknown.validate(domain)

    # Duplicate constraint names
    c1 = CISpec(name="dup", X=["S"], Y=["O"], Z=["A"])
    c2 = CISpec(name="dup", X=["W"], Y=["O"], Z=["A"])
    with pytest.raises(ValueError, match="Duplicate constraint name"):
        validate_constraints([c1, c2], domain)
