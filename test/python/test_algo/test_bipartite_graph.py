############################################################################
# Copyright ESIEE Paris (2023)                                             #
#                                                                          #
# Contributor(s) : Benjamin Perret                                         #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

import contextlib
import os
import subprocess
import sys
import unittest

import networkx as nx
import numpy as np
import higra as hg


def _run_isolated(code, timeout=60):
    """
    Run ``code`` in a new Python process importing the same higra package. Return the completed process.
    """
    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(hg.__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = package_parent + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", "import numpy as np\nimport higra as hg\n" + code],
                          cwd=package_parent, env=env, capture_output=True, text=True, timeout=timeout)


def _reference_matching(num_vertices, sources, targets, weights):
    """
    Cardinality and total weight of a maximum cardinality matching of minimum weight, computed with networkx.

    Among the matchings of maximum cardinality k, maximizing the sum of the weights B - w, equal to k * B minus the
    sum of the weights w, minimizes the sum of the weights w. With integer weights, networkx computes it exactly.
    """
    if len(weights) == 0:
        return 0, 0
    b = 2 * max(abs(int(w)) for w in weights) + 1
    graph = nx.Graph()
    graph.add_nodes_from(range(num_vertices))
    for s, t, w in zip(sources, targets, weights):
        s, t, w = int(s), int(t), int(w)
        # parallel edges: only the lightest one can be part of a matching of minimum weight
        if not graph.has_edge(s, t) or w < graph[s][t]["w"]:
            graph.add_edge(s, t, weight=b - w, w=w)
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    return len(matching), sum(graph[u][v]["w"] for u, v in matching)


_STRUCTURES = ("random", "blocks", "path", "star", "complete", "parallel")
_WEIGHT_CLASSES = ("zero", "constant", "small", "wide", "with_zeros", "signed", "negative", "large")


def _random_bipartite_graph(rng, structure):
    """
    Random bipartite graph with at most 8 vertices on each side, possibly with isolated vertices.

    Vertex ids are shuffled, so that the vertices of a side are not contiguous, and the orientation of each edge
    is random.

    :return: (sources, targets, num_vertices)
    """
    if structure in ("random", "parallel"):
        lhs_size, rhs_size = rng.integers(0, 9, 2)
        density = rng.uniform(0.1, 1)
        edges = [(i, j) for i in range(lhs_size) for j in range(rhs_size) if rng.uniform() < density]
        if structure == "parallel" and len(edges) > 0:
            edges += [edges[i] for i in rng.integers(0, len(edges), rng.integers(1, len(edges) + 1))]
    elif structure == "blocks":
        lhs_size, rhs_size = rng.integers(2, 9, 2)
        lhs_split = rng.integers(1, lhs_size)
        rhs_split = rng.integers(1, rhs_size)
        density = rng.uniform(0.3, 1)
        edges = [(i, j) for i in range(lhs_size) for j in range(rhs_size)
                 if (i < lhs_split) == (j < rhs_split) and rng.uniform() < density]
    elif structure == "path":
        lhs_size = rng.integers(1, 9)
        rhs_size = lhs_size - rng.integers(0, 2)
        edges = [(i, i) for i in range(rhs_size)] + [(i + 1, i) for i in range(lhs_size - 1)]
    elif structure == "star":
        lhs_size, rhs_size = 1, rng.integers(1, 9)
        edges = [(0, j) for j in range(rhs_size)]
    else:  # complete
        lhs_size, rhs_size = rng.integers(0, 9, 2)
        edges = [(i, j) for i in range(lhs_size) for j in range(rhs_size)]

    num_isolated = rng.integers(0, 3)
    num_vertices = int(lhs_size + rhs_size + num_isolated)
    vertex_ids = rng.permutation(num_vertices)
    sources = np.zeros(len(edges), dtype=np.int64)
    targets = np.zeros(len(edges), dtype=np.int64)
    for k, e in enumerate(rng.permutation(len(edges))):
        i, j = edges[e]
        sources[k], targets[k] = vertex_ids[i], vertex_ids[lhs_size + j]
        if rng.uniform() < 0.5:
            sources[k], targets[k] = targets[k], sources[k]
    return sources, targets, num_vertices


def _random_weights(rng, weight_class, sources, targets, num_vertices):
    """
    Random int64 edge weights of the given class for the given graph.
    """
    num_edges = len(sources)
    if weight_class == "zero":
        return np.zeros(num_edges, dtype=np.int64)
    if weight_class == "constant":
        return np.full(num_edges, rng.integers(1, 100), dtype=np.int64)
    if weight_class == "small":
        return rng.integers(1, 4, num_edges)
    if weight_class == "wide":
        return rng.integers(1, 1001, num_edges)
    if weight_class == "with_zeros":
        return rng.integers(0, 3, num_edges)
    if weight_class == "signed":
        return rng.integers(-5, 6, num_edges)
    if weight_class == "negative":
        return rng.integers(-1000, 0, num_edges)
    # large: offset of -2^40 and a range close to the largest one accepted for this graph, using
    # num_vertices // 2 as an upper bound on the size of the smaller side of any coloring
    max_cardinality = max(1, num_vertices // 2)
    max_range = ((2 ** 50 // (2 * num_vertices)) - 1) // max_cardinality
    weights = rng.integers(0, max_range + 1, num_edges)
    if num_edges >= 2:
        weights[rng.permutation(num_edges)[:2]] = (0, max_range)
    return weights - 2 ** 40


class TestBipartiteGraph(unittest.TestCase):

    def test_is_bipartite_graph_empty(self):
        g = hg.UndirectedGraph(0)

        ans, color = hg.is_bipartite_graph(g)

        self.assertTrue(ans)
        self.assertTrue(len(color) == 0)

        ans, color = hg.is_bipartite_graph((g.sources(), g.targets(), g.num_vertices()))

        self.assertTrue(ans)
        self.assertTrue(len(color) == 0)

    def test_is_bipartite_graph_true(self):
        g = hg.UndirectedGraph(6)
        g.add_edges(np.array([0, 0, 4, 2]), np.array([1, 4, 3, 3]))

        ans, color = hg.is_bipartite_graph(g)

        self.assertTrue(ans)
        self.assertTrue(len(color) == 6)
        self.assertTrue(np.all(color[g.sources()] != color[g.targets()]))

        ans, color = hg.is_bipartite_graph((g.sources(), g.targets(), g.num_vertices()))

        self.assertTrue(ans)
        self.assertTrue(len(color) == 6)
        self.assertTrue(np.all(color[g.sources()] != color[g.targets()]))

    def test_is_bipartite_graph_false(self):
        g = hg.UndirectedGraph(6)
        g.add_edges(np.array([0, 0, 1, 1, 2, 1, 5]), np.array([3, 4, 3, 5, 5, 4, 4]))

        ans, color = hg.is_bipartite_graph(g)

        self.assertFalse(ans)
        self.assertTrue(len(color) == 0)

        ans, color = hg.is_bipartite_graph((g.sources(), g.targets(), g.num_vertices()))

        self.assertFalse(ans)
        self.assertTrue(len(color) == 0)

    def test_bipartite_graph_matching_empty(self):
        g = hg.UndirectedGraph(6)
        weights = np.array([])

        edges = hg.bipartite_graph_matching(g, weights)
        self.assertTrue(len(edges) == 0)

    def test_bipartite_graph_matching(self):
        g = hg.UndirectedGraph(6)
        g.add_edges(np.array([0, 0, 1, 1, 2, 1]), np.array([3, 4, 3, 5, 5, 4]))
        weights = np.array([3, 1, 6, 0, 10, 2])

        edges = hg.bipartite_graph_matching(g, weights)
        edge_set = set(edges)

        ref_edge_set = set([4, 0, 5])

        n = g.num_vertices() // 2
        self.assertTrue(len(edges) == n)

        self.assertTrue(edge_set == ref_edge_set)

    def test_bipartite_graph_matching_unbalanced_mixed(self):
        g = hg.UndirectedGraph(7)
        g.add_edges(np.array([5, 5, 1, 1, 4, 6]), np.array([2, 3, 2, 3, 0, 0]))
        weights = np.array([1, 2, 2, 5, 8, 5])

        edges = hg.bipartite_graph_matching(g, weights)
        edge_set = set(edges)

        ref_edge_set = set([1, 2, 5])

        self.assertTrue(edge_set == ref_edge_set)

        edges = hg.bipartite_graph_matching((g.sources(), g.targets(), g.num_vertices()), weights)
        edge_set = set(edges)

        self.assertTrue(edge_set == ref_edge_set)

    def assert_valid_matching(self, sources, targets, edges):
        sources = np.asarray(sources)
        targets = np.asarray(targets)
        self.assertEqual(len(set(edges.tolist())), len(edges))
        vertices = np.concatenate((sources[edges], targets[edges]))
        self.assertEqual(len(np.unique(vertices)), len(vertices))

    def test_bipartite_graph_matching_alternating_path(self):
        num_vertices = 2200
        sources = np.arange(num_vertices - 1)
        targets = sources + 1
        weights = (sources + 1) % 2

        edges = hg.bipartite_graph_matching((sources, targets, num_vertices), weights)

        self.assert_valid_matching(sources, targets, edges)
        self.assertEqual(len(edges), 1100)
        self.assertEqual(np.sum(weights[edges]), 1100)

    def test_bipartite_graph_matching_networkx(self):
        """
        Compare with networkx on 384 random bipartite graphs with at most 8 vertices on each side: 6 structures,
        8 classes of weights, 8 seeds each, and both forms of graph input.

        On graphs this small, a large enough but incorrect penalty for unmatched vertices still gives maximum
        cardinality matchings: this sweep does not replace test_bipartite_graph_matching_alternating_path.
        """
        num_repetitions = 8
        seed = 0
        for structure in _STRUCTURES:
            for weight_class in _WEIGHT_CLASSES:
                for _ in range(num_repetitions):
                    seed += 1
                    with self.subTest(seed=seed, structure=structure, weights=weight_class):
                        self.check_against_networkx(np.random.default_rng(seed), structure, weight_class)

    def check_against_networkx(self, rng, structure, weight_class):
        sources, targets, num_vertices = _random_bipartite_graph(rng, structure)
        weights = _random_weights(rng, weight_class, sources, targets, num_vertices)
        num_edges = len(sources)
        ref_cardinality, ref_weight = _reference_matching(num_vertices, sources, targets, weights)

        graph = hg.UndirectedGraph(num_vertices)
        graph.add_edges(sources, targets)
        for edges in (hg.bipartite_graph_matching(graph, weights),
                      hg.bipartite_graph_matching((sources, targets, num_vertices), weights)):
            self.assertEqual(edges.dtype, np.int64)
            self.assertTrue(np.all((edges >= 0) & (edges < num_edges)))
            self.assert_valid_matching(sources, targets, edges)
            self.assertEqual(len(edges), ref_cardinality)
            self.assertEqual(sum(int(w) for w in weights[edges]), ref_weight)

    def test_bipartite_graph_matching_negative_weights(self):
        g = hg.UndirectedGraph(2)
        g.add_edge(0, 1)
        edges = hg.bipartite_graph_matching(g, np.array([-1]))
        self.assertEqual(edges.tolist(), [0])

        # path 0-1-2-3: the maximum cardinality matching {0, 2} is preferred to the lighter single edge 1
        sources = np.array([0, 1, 2])
        targets = np.array([1, 2, 3])
        weights = np.array([-1, -10, -1])
        edges = hg.bipartite_graph_matching((sources, targets, 4), weights)
        self.assertEqual(set(edges.tolist()), {0, 2})

    def test_bipartite_graph_matching_zero_weights(self):
        # star with 3 leaves: no perfect matching
        sources = np.array([0, 0, 0])
        targets = np.array([1, 2, 3])
        edges = hg.bipartite_graph_matching((sources, targets, 4), np.zeros(3, dtype=np.int64))
        self.assert_valid_matching(sources, targets, edges)
        self.assertEqual(len(edges), 1)

        # complete 3x3 graph
        sources = np.repeat(np.arange(3), 3)
        targets = np.tile(np.arange(3, 6), 3)
        edges = hg.bipartite_graph_matching((sources, targets, 6), np.zeros(9, dtype=np.int64))
        self.assert_valid_matching(sources, targets, edges)
        self.assertEqual(len(edges), 3)

    def test_bipartite_graph_matching_single_edge_isolated(self):
        for weight in (0, 2 ** 31, 2 ** 32, 2 ** 60):
            code = ("g = hg.UndirectedGraph(2)\n"
                    "g.add_edge(0, 1)\n"
                    "print(hg.bipartite_graph_matching(g, np.array([%d], dtype=np.int64)).tolist())\n" % weight)
            result = _run_isolated(code)
            self.assertEqual(result.returncode, 0, msg=(weight, result.stderr))
            self.assertEqual(result.stdout.strip(), "[0]", msg=weight)

    def test_bipartite_graph_matching_weight_range(self):
        sources = np.array([0, 1])
        targets = np.array([2, 3])
        with self.assertRaises(ValueError):
            hg.bipartite_graph_matching((sources, targets, 4), np.array([0, 2 ** 60], dtype=np.int64))

        # largest accepted range for 4 vertices and matchings of at most 2 edges
        num_vertices = 4
        k = 2
        max_range = ((2 ** 50 // (2 * num_vertices)) - 1) // k
        edges = hg.bipartite_graph_matching((sources, targets, num_vertices),
                                            np.array([0, max_range], dtype=np.int64))
        self.assertEqual(set(edges.tolist()), {0, 1})
        with self.assertRaises(ValueError):
            hg.bipartite_graph_matching((sources, targets, num_vertices),
                                        np.array([0, max_range + 1], dtype=np.int64))

    def test_bipartite_graph_matching_integer_dtypes(self):
        # two parallel edges: the lighter one must be returned, whatever the integer dtype and the magnitude
        g = hg.UndirectedGraph(2)
        g.add_edges([0, 0], [1, 1])
        cases = [
            (np.uint64, [2 ** 64 - 1, 2 ** 64 - 2], [1]),
            (np.uint64, [2 ** 63, 2 ** 63 - 1], [1]),
            (np.uint64, [2 ** 63 - 1, 2 ** 63], [0]),
            (np.int64, [-2 ** 63, -2 ** 63 + 1], [0]),
            (np.int64, [2 ** 63 - 1, 2 ** 63 - 2], [1]),
            (np.uint32, [2 ** 32 - 1, 2 ** 31], [1]),
            (np.uint8, [255, 0], [1]),
            (np.int8, [127, -128], [1]),
            (np.int8, [-128, 127], [0]),
        ]
        for dtype, weights, expected in cases:
            edges = hg.bipartite_graph_matching(g, np.array(weights, dtype=dtype))
            self.assertEqual(edges.tolist(), expected, msg=(dtype, weights))

        # the range, not the magnitude, is limited: [0, 2^64 - 1] is too large, even for this graph
        with self.assertRaises(ValueError):
            hg.bipartite_graph_matching(g, np.array([0, 2 ** 64 - 1], dtype=np.uint64))

        # lists of Python integers are exact, whatever their magnitude
        for weights, expected in (([2 ** 63, 2 ** 63 - 1], [1]),
                                  ([2 ** 64 - 1, 2 ** 64 - 2], [1]),
                                  ([2 ** 70 + 1, 2 ** 70], [1]),
                                  ([-2 ** 70, -2 ** 70 + 1], [0]),
                                  ([np.uint64(2 ** 64 - 1), 2 ** 64 - 2], [1])):
            self.assertEqual(hg.bipartite_graph_matching(g, weights).tolist(), expected, msg=weights)
        self.assertEqual(hg.bipartite_graph_matching(g, np.array([2 ** 70 + 1, 2 ** 70], dtype=object)).tolist(),
                         [1])
        with self.assertRaises(ValueError):
            hg.bipartite_graph_matching(g, [0, 2 ** 70])
        with self.assertRaises(ValueError):
            hg.bipartite_graph_matching(g, [2 ** 70])

        # large unsigned weights with a small range keep the maximum cardinality matching of minimum weight
        g = hg.UndirectedGraph(4)
        g.add_edges([0, 1, 2], [1, 2, 3])
        offset = 2 ** 63 + 5
        edges = hg.bipartite_graph_matching(g, np.array([offset + 3, offset, offset + 3], dtype=np.uint64))
        self.assertEqual(set(edges.tolist()), {0, 2})

    def test_bipartite_graph_matching_weight_range_large_graph(self):
        # balanced graph with 1000 vertices, a perfect matching, and weights in [0, 10^14)
        code = """
rng = np.random.default_rng(0)
half = 500
degree = 4
rows = np.concatenate((np.repeat(np.arange(half), degree), np.arange(half)))
cols = np.concatenate((rng.integers(0, half, half * degree), rng.permutation(half)))
key = np.unique(rows * half + cols)
rows = key // half
cols = key % half
weights = rng.integers(0, 10 ** 14, len(rows)).astype(np.int64)
try:
    hg.bipartite_graph_matching((rows, cols + half, 2 * half), weights)
    print("no error")
except ValueError:
    print("ValueError")
"""
        result = _run_isolated(code)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(result.stdout.strip(), "ValueError")

    def test_bipartite_graph_matching_weight_inputs(self):
        g = hg.UndirectedGraph(6)
        g.add_edges(np.array([0, 0, 1, 1, 2, 1]), np.array([3, 4, 3, 5, 5, 4]))
        weights = [3, 1, 6, 0, 10, 2]
        ref_edges = hg.bipartite_graph_matching(g, np.array(weights))

        edges = hg.bipartite_graph_matching(g, weights)
        self.assertEqual(set(edges.tolist()), set(ref_edges.tolist()))

        with self.assertRaises(ValueError):
            hg.bipartite_graph_matching(g, np.array(weights[:-1]))

        with self.assertRaises(ValueError):
            hg.bipartite_graph_matching(g, np.array(weights).reshape((6, 1)))

        float_weights = np.array([3.5, 1.2, 6.9, 0.1, 10.8, 2.3])
        with self.assertWarns(RuntimeWarning):
            edges = hg.bipartite_graph_matching(g, float_weights)
        self.assertEqual(set(edges.tolist()), set(ref_edges.tolist()))

        for bad_value in (np.nan, np.inf, -np.inf, 2.0 ** 63, -2.0 ** 63 - 2 ** 11, 1e30, -1e30):
            bad_weights = float_weights.copy()
            bad_weights[2] = bad_value
            with self.assertRaises(ValueError, msg=bad_value):
                with self.assertWarns(RuntimeWarning) if np.isfinite(bad_value) else contextlib.nullcontext():
                    hg.bipartite_graph_matching(g, bad_weights)

        # list mixing floats and integers: float path
        with self.assertWarns(RuntimeWarning):
            edges = hg.bipartite_graph_matching(g, [3.5, 1, 6, 0, 10, 2])
        self.assertEqual(set(edges.tolist()), set(ref_edges.tolist()))
        with self.assertRaises(ValueError):
            with self.assertWarns(RuntimeWarning):
                hg.bipartite_graph_matching(g, [3.5, 1, 6, 0, 10, 2 ** 70])

        # limits of int64 after truncation
        two_edges = hg.UndirectedGraph(2)
        two_edges.add_edges([0, 0], [1, 1])
        with self.assertWarns(RuntimeWarning):
            edges = hg.bipartite_graph_matching(two_edges, np.array([-2.0 ** 63 + 2 ** 11, -2.0 ** 63]))
        self.assertEqual(edges.tolist(), [1])
