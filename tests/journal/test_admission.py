"""E0.1 and E0.2 correctness tests for SepIndex, MultiSepIndex, and DSepIndex."""

from __future__ import annotations

import itertools
import random

import networkx as nx
import pytest

from privci_j.admission import (
    DSepIndex,
    MultiSepIndex,
    SepIndex,
    brute_force_separates,
    pgmpy_d_separates,
)
from privci_j.constraints import CISpec


def _random_constraint(rng: random.Random, attrs: list[str], allow_empty_z: bool = True) -> CISpec:
    perm = list(attrs)
    rng.shuffle(perm)
    nx_sz = rng.randint(1, max(1, min(2, len(attrs) - 2)))
    ny_sz = rng.randint(1, max(1, min(2, len(attrs) - nx_sz - 1)))
    max_z = len(attrs) - nx_sz - ny_sz
    nz_min = 0 if allow_empty_z else min(1, max_z)
    nz_sz = rng.randint(nz_min, min(2, max_z)) if max_z > 0 else 0
    X = tuple(perm[:nx_sz])
    Y = tuple(perm[nx_sz : nx_sz + ny_sz])
    Z = tuple(perm[nx_sz + ny_sz : nx_sz + ny_sz + nz_sz])
    return CISpec(name="c", X=X, Y=Y, Z=Z)


def test_sep_index_matches_brute_force_on_5000_sequences() -> None:
    """E0.1: Compare SepIndex against brute-force graph separation on 5,000 random sequences."""
    rng = random.Random(202601)

    for seq_idx in range(5000):
        d = rng.randint(5, 9)
        attrs = [f"v{i}" for i in range(d)]
        constraint = _random_constraint(rng, attrs, allow_empty_z=True)

        sep = SepIndex(attrs, constraint)
        committed: list[tuple[str, ...]] = []

        n_steps = rng.randint(4, 12)
        for _ in range(n_steps):
            k = rng.randint(1, min(3, d))
            cand = tuple(rng.sample(attrs, k))

            expected = brute_force_separates(attrs, committed + [cand], constraint)
            actual = sep.admits(cand)
            assert actual == expected, (
                f"Mismatch at sequence {seq_idx}, constraint={constraint}, "
                f"committed={committed}, cand={cand}: sep={actual}, brute={expected}"
            )

            if actual and rng.random() < 0.7:
                sep.commit(cand)
                committed.append(cand)
            elif not actual:
                with pytest.raises(ValueError, match="violates constraint"):
                    sep.commit(cand)

        # Verify side assignments match actual components in scope_graph \ Z
        sides = sep.side_assignment()
        g = nx.Graph()
        g.add_nodes_from(attrs)
        for s in committed:
            for u, v in itertools.combinations(s, 2):
                g.add_edge(u, v)
        g.remove_nodes_from(constraint.Z)
        x_set, y_set = set(constraint.X), set(constraint.Y)
        for w in constraint.free_attrs(attrs):
            comp = nx.node_connected_component(g, w)
            if comp & x_set:
                assert sides[w] == "L"
            elif comp & y_set:
                assert sides[w] == "R"
            else:
                assert sides[w] == "isolated"


def test_sep_index_matches_legacy_violates_fairness_on_trees() -> None:
    """Verify SepIndex agrees with the legacy all-simple-paths fairness check (Issue 2)."""
    rng = random.Random(77)
    attrs = ["S", "O", "A", "W1", "W2", "W3"]
    constraint = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])

    def legacy_violates_fairness(graph: nx.Graph, proc: str, target: str, admissible: set[str]) -> bool:
        if not nx.has_path(graph, proc, target):
            return False
        for path in nx.all_simple_paths(graph, source=proc, target=target):
            if not any(v in admissible for v in path[1:-1]):
                return True
        return False

    for _ in range(200):
        sep = SepIndex(attrs, constraint)
        graph = nx.Graph()
        graph.add_nodes_from(attrs)
        pairs = list(itertools.combinations(attrs, 2))
        rng.shuffle(pairs)
        for u, v in pairs:
            graph.add_edge(u, v)
            legacy_ok = not legacy_violates_fairness(graph, "S", "O", {"A"})
            assert sep.admits((u, v)) == legacy_ok
            if legacy_ok:
                sep.commit((u, v))
            else:
                graph.remove_edge(u, v)


def test_multi_sep_index_batch_and_atomicity() -> None:
    attrs = ["S", "O", "A", "W1", "W2"]
    c1 = CISpec(name="c1", X=["S"], Y=["O"], Z=["A"])
    c2 = CISpec(name="c2", X=["W1"], Y=["O"], Z=["A", "S"])
    multi = MultiSepIndex(attrs, [c1, c2])

    assert multi.admits(("S", "W1"))
    multi.commit(("S", "W1"))

    # Batch fails on second scope without mutating multi
    assert not multi.admits_batch([("A", "W2"), ("W2", "O"), ("W1", "W2")])
    assert multi.admits_batch([("A", "W2"), ("W2", "O")])

    # Atomic commit failure leaves both sub-indices unchanged
    with pytest.raises(ValueError):
        multi.commit(("W1", "O"))
    assert multi.admits(("A", "O"))
    assert set(multi.side_assignments().keys()) == {"c1", "c2"}


def test_multi_sep_index_generator_safety() -> None:
    """One-shot iterators/generators must not exhaust on the first constraint and skip the rest."""
    attrs = ["S", "O", "A", "W"]
    # c1 admits ("W", "O") (W is free), while c2 forbids ("W", "O") (W in X, O in Y).
    c1 = CISpec(name="c1", X=["S"], Y=["O"], Z=["A"])
    c2 = CISpec(name="c2", X=["W"], Y=["O"], Z=["A"])
    multi = MultiSepIndex(attrs, [c1, c2])

    # Generator targeting ("W", "O"): c1 admits, c2 MUST reject
    gen_admit = (col for col in ("W", "O"))
    assert multi.admits(gen_admit) is False

    gen_commit = (col for col in ("W", "O"))
    with pytest.raises(ValueError, match="inadmissible"):
        multi.commit(gen_commit)

    # Generator for an admissible scope commits across all constraints
    multi.commit((col for col in ("S", "W")))
    assert multi.side_assignments()["c1"]["W"] == "L"
    assert multi.admits(("W", "O")) is False

    # admits_batch with generator scopes
    assert (
        multi.admits_batch([(col for col in ("S", "A")), (col for col in ("W", "O"))])
        is False
    )

    # Bare strings must raise TypeError
    with pytest.raises(TypeError):
        multi.admits("SO")
    with pytest.raises(TypeError):
        multi.commit("SO")
    with pytest.raises(TypeError):
        multi.admits_batch(["SO"])


def test_dsep_index_matches_pgmpy_on_2000_dags() -> None:
    """E0.2: Compare DSepIndex against pgmpy DAG.is_dconnected on 2,000 random DAGs."""
    rng = random.Random(202602)

    for dag_idx in range(2000):
        d = rng.randint(5, 8)
        attrs = [f"v{i}" for i in range(d)]
        c1 = _random_constraint(rng, attrs, allow_empty_z=True)
        dsep = DSepIndex(attrs, [c1])

        order = list(attrs)
        rng.shuffle(order)
        committed_edges: list[tuple[str, str]] = []

        for pos, child in enumerate(order):
            avail_parents = order[:pos]
            if not avail_parents:
                assert dsep.admits((child, ()))
                continue

            # Test multiple candidate parent sets for each node
            for _ in range(2):
                k = rng.randint(0, min(3, len(avail_parents)))
                parents = tuple(rng.sample(avail_parents, k))
                cand_edges = committed_edges + [(p, child) for p in parents]
                expected = pgmpy_d_separates(cand_edges, attrs, c1)
                actual = dsep.admits((child, parents))
                assert actual == expected, (
                    f"Mismatch at dag {dag_idx}, constraint={c1}, "
                    f"edges={committed_edges}, cand=({child}, {parents}): "
                    f"dsep={actual}, pgmpy={expected}"
                )
                if actual and len(parents) > 0 and rng.random() < 0.65:
                    dsep.commit((child, parents))
                    committed_edges.extend((p, child) for p in parents)
                    break


def test_dsep_index_colliders_and_cycle_rollback() -> None:
    attrs = ["S", "O", "A", "W", "D"]
    c = CISpec(name="main", X=["S"], Y=["O"], Z=["A"])
    dsep = DSepIndex(attrs, [c])

    # Collider S -> W <- O keeps S _|_ O | A
    dsep.commit(("W", ("S", "O")))
    assert nx.is_d_separator(dsep.graph, {"S"}, {"O"}, {"A"})

    # Self-loop and cycle must be rejected cleanly without corrupting the DAG
    assert not dsep.admits(("S", ("S",)))
    assert not dsep.admits(("S", ("W",)))
    assert set(dsep.graph.edges()) == {("S", "W"), ("O", "W")}

    # Conditioning on collider W or its descendant D opens the path S -> W <- O
    dsep_obs_w = DSepIndex(attrs, [CISpec(name="obs_w", X=["S"], Y=["O"], Z=["A", "W"])])
    assert not dsep_obs_w.admits(("W", ("S", "O")))

    dsep_obs_d = DSepIndex(attrs, [CISpec(name="obs_d", X=["S"], Y=["O"], Z=["A", "D"])])
    dsep_obs_d.commit(("W", ("S", "O")))
    assert not dsep_obs_d.admits(("D", ("W",)))
