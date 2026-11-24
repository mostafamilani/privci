"""Constraint specification, YAML config loading, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping, Sequence

import yaml


def _normalize_attr_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    """Convert an attribute iterable into a tuple of strings, rejecting bare strings."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"Field '{field_name}' must be a sequence of attribute names, not a bare string {value!r}."
        )
    if not isinstance(value, Iterable):
        raise TypeError(f"Field '{field_name}' must be an iterable of attribute names.")
    return tuple(str(v) for v in value)


@dataclass(frozen=True)
class CISpec:
    """Conditional independence constraint X _|_ Y | Z."""

    name: str
    X: tuple[str, ...]
    Y: tuple[str, ...]
    Z: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "X", _normalize_attr_tuple(self.X, "X"))
        object.__setattr__(self, "Y", _normalize_attr_tuple(self.Y, "Y"))
        object.__setattr__(self, "Z", _normalize_attr_tuple(self.Z, "Z"))
        self.validate()

    def validate(self, domain_attrs: Collection[str] | None = None) -> None:
        """Validate endpoints, disjointness, uniqueness, and optional domain membership."""
        if not self.name.strip():
            raise ValueError("Constraint name must be a non-empty string.")
        if len(self.X) == 0:
            raise ValueError(f"Constraint '{self.name}': endpoint X must be non-empty.")
        if len(self.Y) == 0:
            raise ValueError(f"Constraint '{self.name}': endpoint Y must be non-empty.")

        for label, group in (("X", self.X), ("Y", self.Y), ("Z", self.Z)):
            if len(group) != len(set(group)):
                raise ValueError(
                    f"Constraint '{self.name}': duplicate attributes in {label}: {group}."
                )

        set_x, set_y, set_z = set(self.X), set(self.Y), set(self.Z)
        overlap_xy = set_x & set_y
        overlap_xz = set_x & set_z
        overlap_yz = set_y & set_z
        if overlap_xy or overlap_xz or overlap_yz:
            raise ValueError(
                f"Constraint '{self.name}': X, Y, and Z must be pairwise disjoint "
                f"(overlaps: X&Y={sorted(overlap_xy)}, X&Z={sorted(overlap_xz)}, Y&Z={sorted(overlap_yz)})."
            )

        if domain_attrs is not None:
            domain_set = set(domain_attrs)
            missing = [a for a in self.all_attrs() if a not in domain_set]
            if missing:
                raise ValueError(
                    f"Constraint '{self.name}': unknown attribute(s) {missing} not in domain {sorted(domain_set)}."
                )

    def all_attrs(self) -> tuple[str, ...]:
        """Return (X + Y + Z) in canonical constraint order."""
        return self.X + self.Y + self.Z

    def free_attrs(self, domain_attrs: Iterable[str]) -> tuple[str, ...]:
        """Return domain attributes not appearing in X, Y, or Z."""
        used = set(self.all_attrs())
        return tuple(a for a in domain_attrs if a not in used)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON/YAML-compatible dictionary."""
        return {
            "name": self.name,
            "X": list(self.X),
            "Y": list(self.Y),
            "Z": list(self.Z),
        }


@dataclass(frozen=True)
class DatasetSpec:
    """Dataset roles, CI constraints, and downstream ML metadata."""

    name: str
    roles: dict[str, tuple[str, ...]]
    constraints: tuple[CISpec, ...]
    ml: dict[str, Any]
    data_dir: str | None = None

    def validate(self, domain_attrs: Collection[str]) -> None:
        """Validate roles, ML columns, and constraints against domain_attrs."""
        domain_set = set(domain_attrs)

        for role_name, cols in self.roles.items():
            missing = [c for c in cols if c not in domain_set]
            if missing:
                raise ValueError(
                    f"Dataset '{self.name}' role '{role_name}': unknown attribute(s) {missing}."
                )

        if self.ml:
            ml_inputs = self.ml.get("inputs", [])
            missing_inputs = [c for c in ml_inputs if c not in domain_set]
            if missing_inputs:
                raise ValueError(
                    f"Dataset '{self.name}' ml.inputs: unknown attribute(s) {missing_inputs}."
                )
            for key in ("label", "protected"):
                val = self.ml.get(key)
                if val is not None and val not in domain_set:
                    raise ValueError(
                        f"Dataset '{self.name}' ml.{key}: unknown attribute {val!r}."
                    )

        validate_constraints(self.constraints, domain_attrs)


def validate_constraints(
    constraints: Sequence[CISpec], domain_attrs: Collection[str]
) -> None:
    """Validate every constraint against domain_attrs and check unique names."""
    seen_names: set[str] = set()
    for c in constraints:
        if c.name in seen_names:
            raise ValueError(f"Duplicate constraint name '{c.name}'.")
        seen_names.add(c.name)
        c.validate(domain_attrs)


def load_journal_config(path: str | Path) -> dict[str, Any]:
    """Load a journal YAML config and resolve any relative `datasets_file` include."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {cfg_path} must be a YAML mapping.")

    datasets_file = cfg.get("datasets_file")
    if datasets_file is not None:
        ds_path = Path(datasets_file)
        if not ds_path.is_absolute():
            ds_path = cfg_path.parent / ds_path
        with ds_path.open("r", encoding="utf-8") as f:
            included = yaml.safe_load(f) or {}
        if "datasets" not in included or not isinstance(included["datasets"], dict):
            raise ValueError(f"Included datasets_file {ds_path} must define a 'datasets' mapping.")
        merged_datasets = dict(included["datasets"])
        if isinstance(cfg.get("datasets"), dict):
            merged_datasets.update(cfg["datasets"])
        cfg = dict(cfg)
        cfg["datasets"] = merged_datasets

    return cfg


def _parse_dataset_entry(name: str, entry: Mapping[str, Any]) -> DatasetSpec:
    roles_raw = entry.get("roles") or {}
    if not isinstance(roles_raw, Mapping):
        raise ValueError(f"Dataset '{name}': 'roles' must be a mapping.")
    roles = {
        str(k): _normalize_attr_tuple(v, f"datasets.{name}.roles.{k}")
        for k, v in roles_raw.items()
    }

    constraints_raw = entry.get("constraints")
    if not constraints_raw:
        raise ValueError(f"Dataset '{name}': 'constraints' must be a non-empty list.")
    constraints = tuple(
        CISpec(
            name=c.get("name", f"c{idx}"),
            X=c.get("X"),
            Y=c.get("Y"),
            Z=c.get("Z", ()),
        )
        for idx, c in enumerate(constraints_raw)
    )

    seen: set[str] = set()
    for c in constraints:
        if c.name in seen:
            raise ValueError(f"Dataset '{name}': duplicate constraint name '{c.name}'.")
        seen.add(c.name)

    ml_raw = dict(entry.get("ml") or {})
    if "inputs" in ml_raw:
        ml_raw["inputs"] = list(_normalize_attr_tuple(ml_raw["inputs"], f"datasets.{name}.ml.inputs"))

    data_dir = entry.get("data_dir")
    return DatasetSpec(
        name=name,
        roles=roles,
        constraints=constraints,
        ml=ml_raw,
        data_dir=str(data_dir) if data_dir is not None else None,
    )


def load_dataset_specs(
    cfg: Mapping[str, Any],
    domain_map: Mapping[str, Collection[str]] | None = None,
) -> dict[str, DatasetSpec]:
    """Parse `cfg['datasets']` into validated `DatasetSpec` objects."""
    datasets_raw = cfg.get("datasets")
    if not isinstance(datasets_raw, Mapping):
        raise ValueError("Config must contain a 'datasets' mapping.")

    specs: dict[str, DatasetSpec] = {}
    for raw_name, entry in datasets_raw.items():
        name = str(raw_name).strip().lower()
        spec = _parse_dataset_entry(name, entry)
        if domain_map is not None and name in domain_map:
            spec.validate(domain_map[name])
        specs[name] = spec
    return specs


def load_constraints(
    cfg: Mapping[str, Any],
    dataset: str,
    domain_attrs: Collection[str] | None = None,
) -> list[CISpec]:
    """Load and optionally validate constraints for a single dataset."""
    datasets_raw = cfg.get("datasets")
    if not isinstance(datasets_raw, Mapping):
        raise ValueError("Config must contain a 'datasets' mapping.")

    key = dataset.strip().lower()
    lookup = {str(k).strip().lower(): k for k in datasets_raw}
    if key not in lookup:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {sorted(lookup)}")

    spec = _parse_dataset_entry(key, datasets_raw[lookup[key]])
    if domain_attrs is not None:
        spec.validate(domain_attrs)
    return list(spec.constraints)
