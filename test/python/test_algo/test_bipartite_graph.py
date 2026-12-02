############################################################################
# Copyright ESIEE Paris (2023)                                             #
#                                                                          #
# Contributor(s) : Benjamin Perret                                         #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

import os
import subprocess
import sys
import unittest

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

        for bad_value in (np.nan, np.inf, -np.inf):
            bad_weights = float_weights.copy()
            bad_weights[2] = bad_value
            with self.assertRaises(ValueError):
                hg.bipartite_graph_matching(g, bad_weights)
