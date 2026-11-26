"""Graph separation and d-separation admission tests (SepIndex, MultiSepIndex, DSepIndex)."""

from __future__ import annotations

import itertools
from typing import Iterable, Sequence

import networkx as nx
from pgmpy.base import DAG

from privci_j.constraints import CISpec


class SepIndex:
    """Incremental undirected graph separation index for one CI constraint X _|_ Y | Z."""

    def __init__(self, attrs: Iterable[str], constraint: CISpec) -> None:
        self._attrs: tuple[str, ...] = tuple(dict.fromkeys(str(a) for a in attrs))
        self._attr_set: frozenset[str] = frozenset(self._attrs)
        constraint.validate(self._attr_set)
        self._constraint: CISpec = constraint
        self._z_set: frozenset[str] = frozenset(constraint.Z)

        x_set = set(constraint.X)
        y_set = set(constraint.Y)
        non_z = [v for v in self._attrs if v not in self._z_set]
        self._parent: dict[str, str] = {v: v for v in non_z}
        self._rank: dict[str, int] = {v: 0 for v in non_z}
        self._flag_x: dict[str, bool] = {v: (v in x_set) for v in non_z}
        self._flag_y: dict[str, bool] = {v: (v in y_set) for v in non_z}

    @property
    def constraint(self) -> CISpec:
        return self._constraint

    @property
    def attrs(self) -> tuple[str, ...]:
        return self._attrs

    def _find(self, v: str) -> str:
        parent = self._parent
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def _validate_scope(self, scope: Iterable[str]) -> tuple[str, ...]:
        if isinstance(scope, (str, bytes)):
            raise TypeError(f"Scope must be an iterable of attribute names, not {scope!r}.")
        scope_t = tuple(str(v) for v in scope)
        unknown = [v for v in scope_t if v not in self._attr_set]
        if unknown:
            raise ValueError(f"Unknown attribute(s) {unknown} in scope {scope_t}.")
        return scope_t

    def admits(self, scope: Iterable[str]) -> bool:
        """Return True iff adding scope keeps X and Y separated given Z."""
        scope_t = self._validate_scope(scope)
        roots = {self._find(v) for v in scope_t if v not in self._z_set}
        has_x = any(self._flag_x[r] for r in roots)
        has_y = any(self._flag_y[r] for r in roots)
        return not (has_x and has_y)

    def commit(self, scope: Iterable[str]) -> None:
        """Merge non-Z attributes of scope; raises ValueError if scope is inadmissible."""
        scope_t = self._validate_scope(scope)
        roots = [self._find(v) for v in scope_t if v not in self._z_set]
        unique_roots = list(dict.fromkeys(roots))
        has_x = any(self._flag_x[r] for r in unique_roots)
        has_y = any(self._flag_y[r] for r in unique_roots)
        if has_x and has_y:
            raise ValueError(
                f"Scope {scope_t} violates constraint '{self._constraint.name}' and cannot be committed."
            )
        if len(unique_roots) <= 1:
            return

        main_root = unique_roots[0]
        for other in unique_roots[1:]:
            r1 = self._find(main_root)
            r2 = self._find(other)
            if r1 == r2:
                continue
            if self._rank[r1] < self._rank[r2]:
                r1, r2 = r2, r1
            self._parent[r2] = r1
            if self._rank[r1] == self._rank[r2]:
                self._rank[r1] += 1
            self._flag_x[r1] = self._flag_x[r1] or self._flag_x[r2]
            self._flag_y[r1] = self._flag_y[r1] or self._flag_y[r2]
            main_root = r1

    def copy(self) -> "SepIndex":
        """Return an independent shallow-copied SepIndex for speculative checks."""
        clone = object.__new__(SepIndex)
        clone._attrs = self._attrs
        clone._attr_set = self._attr_set
        clone._constraint = self._constraint
        clone._z_set = self._z_set
        clone._parent = dict(self._parent)
        clone._rank = dict(self._rank)
        clone._flag_x = dict(self._flag_x)
        clone._flag_y = dict(self._flag_y)
        return clone

    def side_assignment(self) -> dict[str, str]:
        """Classify each free attribute as 'L' (X side), 'R' (Y side), or 'isolated'."""
        sides: dict[str, str] = {}
        for w in self._constraint.free_attrs(self._attrs):
            root = self._find(w)
            if self._flag_x[root]:
                sides[w] = "L"
            elif self._flag_y[root]:
                sides[w] = "R"
            else:
                sides[w] = "isolated"
        return sides


class MultiSepIndex:
    """Conjunction of SepIndex instances across multiple CI constraints."""

    def __init__(self, attrs: Iterable[str], constraints: Sequence[CISpec]) -> None:
        self._attrs: tuple[str, ...] = tuple(dict.fromkeys(str(a) for a in attrs))
        self._indices: tuple[SepIndex, ...] = tuple(
            SepIndex(self._attrs, c) for c in constraints
        )

    @property
    def attrs(self) -> tuple[str, ...]:
        return self._attrs

    @property
    def constraints(self) -> tuple[CISpec, ...]:
        return tuple(idx.constraint for idx in self._indices)

    def admits(self, scope: Iterable[str]) -> bool:
        """Return True iff every constraint index admits scope."""
        if isinstance(scope, (str, bytes)):
            raise TypeError(f"Scope must be an iterable of attribute names, not {scope!r}.")
        scope = tuple(scope)
        return all(idx.admits(scope) for idx in self._indices)

    def admits_batch(self, scopes: Sequence[Iterable[str]]) -> bool:
        """Return True iff committing all scopes sequentially keeps every constraint satisfied."""
        clone = self.copy()
        for raw_scope in scopes:
            if isinstance(raw_scope, (str, bytes)):
                raise TypeError(
                    f"Scope must be an iterable of attribute names, not {raw_scope!r}."
                )
            scope = tuple(raw_scope)
            if not clone.admits(scope):
                return False
            clone.commit(scope)
        return True

    def commit(self, scope: Iterable[str]) -> None:
        """Atomically commit scope to every constraint index (or raise ValueError)."""
        if isinstance(scope, (str, bytes)):
            raise TypeError(f"Scope must be an iterable of attribute names, not {scope!r}.")
        scope = tuple(scope)
        if not self.admits(scope):
            raise ValueError(f"Scope {scope!r} is inadmissible for at least one constraint.")
        for idx in self._indices:
            idx.commit(scope)

    def copy(self) -> "MultiSepIndex":
        clone = object.__new__(MultiSepIndex)
        clone._attrs = self._attrs
        clone._indices = tuple(idx.copy() for idx in self._indices)
        return clone

    def side_assignments(self) -> dict[str, dict[str, str]]:
        """Return side assignments keyed by constraint name."""
        return {idx.constraint.name: idx.side_assignment() for idx in self._indices}


class DSepIndex:
    """Directed DAG d-separation admission index using networkx.is_d_separator."""

    def __init__(self, attrs: Iterable[str], constraints: Sequence[CISpec]) -> None:
        self._attrs: tuple[str, ...] = tuple(dict.fromkeys(str(a) for a in attrs))
        self._attr_set: frozenset[str] = frozenset(self._attrs)
        seen_names: set[str] = set()
        for c in constraints:
            if c.name in seen_names:
                raise ValueError(f"Duplicate constraint name '{c.name}'.")
            seen_names.add(c.name)
            c.validate(self._attr_set)
        self._constraints: tuple[CISpec, ...] = tuple(constraints)
        self._graph: nx.DiGraph = nx.DiGraph()
        self._graph.add_nodes_from(self._attrs)

    @property
    def attrs(self) -> tuple[str, ...]:
        return self._attrs

    @property
    def constraints(self) -> tuple[CISpec, ...]:
        return self._constraints

    @property
    def graph(self) -> nx.DiGraph:
        return self._graph.copy()

    def _validate_candidate(
        self, candidate: tuple[str, Iterable[str]]
    ) -> tuple[str, tuple[str, ...]]:
        child, parents = candidate
        child_s = str(child)
        if child_s not in self._attr_set:
            raise ValueError(f"Unknown child attribute {child_s!r}.")
        if isinstance(parents, (str, bytes)):
            raise TypeError(f"parents must be an iterable of attribute names, not {parents!r}.")
        parents_t = tuple(dict.fromkeys(str(p) for p in parents))
        unknown = [p for p in parents_t if p not in self._attr_set]
        if unknown:
            raise ValueError(f"Unknown parent attribute(s) {unknown} for child {child_s!r}.")
        return child_s, parents_t

    def admits(self, candidate: tuple[str, Iterable[str]]) -> bool:
        """Return True iff adding parents -> child stays acyclic and d-separated for all constraints."""
        child, parents = self._validate_candidate(candidate)
        if child in parents:
            return False

        new_edges = [(p, child) for p in parents if not self._graph.has_edge(p, child)]
        self._graph.add_edges_from(new_edges)
        try:
            if not nx.is_directed_acyclic_graph(self._graph):
                return False
            for c in self._constraints:
                if not nx.is_d_separator(self._graph, set(c.X), set(c.Y), set(c.Z)):
                    return False
            return True
        finally:
            self._graph.remove_edges_from(new_edges)

    def commit(self, candidate: tuple[str, Iterable[str]]) -> None:
        """Add edges parents -> child to the DAG; raises ValueError if inadmissible."""
        child, parents = self._validate_candidate(candidate)
        if not self.admits((child, parents)):
            raise ValueError(
                f"Candidate ({child!r}, {parents!r}) is cyclic or violates d-separation."
            )
        self._graph.add_edges_from((p, child) for p in parents)

    def copy(self) -> "DSepIndex":
        clone = object.__new__(DSepIndex)
        clone._attrs = self._attrs
        clone._attr_set = self._attr_set
        clone._constraints = self._constraints
        clone._graph = self._graph.copy()
        return clone


def brute_force_separates(
    attrs: Iterable[str],
    scopes: Sequence[Iterable[str]],
    constraint: CISpec,
) -> bool:
    """Reference brute-force undirected separation checker for E0 tests."""
    attr_list = tuple(dict.fromkeys(str(a) for a in attrs))
    constraint.validate(attr_list)

    graph = nx.Graph()
    graph.add_nodes_from(attr_list)
    for scope in scopes:
        nodes = list(dict.fromkeys(str(v) for v in scope))
        for u, v in itertools.combinations(nodes, 2):
            graph.add_edge(u, v)

    graph.remove_nodes_from(constraint.Z)
    x_set = set(constraint.X)
    y_set = set(constraint.Y)
    for comp in nx.connected_components(graph):
        if (comp & x_set) and (comp & y_set):
            return False
    return True


def pgmpy_d_separates(
    edges: Sequence[tuple[str, str]],
    attrs: Iterable[str],
    constraint: CISpec,
) -> bool:
    """Reference pgmpy d-separation checker for E0 tests."""
    attr_list = tuple(dict.fromkeys(str(a) for a in attrs))
    constraint.validate(attr_list)

    dag = DAG()
    dag.add_nodes_from(attr_list)
    dag.add_edges_from(edges)

    observed = list(constraint.Z)
    for x in constraint.X:
        for y in constraint.Y:
            if dag.is_dconnected(x, y, observed=observed):
                return False
    return True
