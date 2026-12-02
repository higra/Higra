############################################################################
# Copyright ESIEE Paris (2018)                                             #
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

import higra as hg
import numpy as np


def _run_isolated(code, timeout=60):
    """
    Run ``code`` in a new Python process importing the same higra package. Return the completed process.
    """
    package_parent = os.path.dirname(os.path.dirname(os.path.abspath(hg.__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = package_parent + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", "import numpy as np\nimport higra as hg\n" + code],
                          cwd=package_parent, env=env, capture_output=True, text=True, timeout=timeout)


class TestGraphImage(unittest.TestCase):

    def test_graph_4_adjacency_2_khalimsky(self):
        g = hg.get_4_adjacency_graph((2, 3))
        data = np.asarray((1, 0, 2, 1, 1, 1, 2))

        ref = np.asarray(((0, 1, 0, 2, 0),
                          (0, 1, 1, 2, 1),
                          (0, 1, 0, 2, 0)))
        r = hg.graph_4_adjacency_2_khalimsky(g, data)
        self.assertTrue(np.allclose(ref, r))

    def test_khalimsky_2_graph_4_adjacency(self):
        data = np.asarray((1, 0, 2, 1, 1, 1, 2))

        ref = np.asarray(((0, 1, 0, 2, 0),
                          (0, 1, 1, 2, 1),
                          (0, 1, 0, 2, 0)))
        graph, weights = hg.khalimsky_2_graph_4_adjacency(ref)
        shape = hg.CptGridGraph.get_shape(graph)
        self.assertTrue(np.allclose(shape, (2, 3)))
        self.assertTrue(np.allclose(data, weights))

        _, weights2 = hg.khalimsky_2_graph_4_adjacency(ref, graph=graph)
        self.assertTrue(np.allclose(data, weights2))

    def test_get_4_adjacency_graph(self):
        shape = (2, 3)
        graph = hg.get_4_adjacency_graph(shape)

        self.assertTrue(graph.num_vertices() == 6)

        res_edges = set(zip(*graph.edge_list()))
        ref_edges = set(((0, 1), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (4, 5)))

        self.assertTrue(ref_edges == res_edges)

    def test_get_8_adjacency_graph(self):
        shape = (2, 3)
        graph = hg.get_8_adjacency_graph(shape)

        self.assertTrue(graph.num_vertices() == 6)

        res_edges = set(zip(*graph.edge_list()))
        ref_edges = set(((0, 1), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (1, 5), (2, 4), (2, 5), (3, 4), (4, 5)))

        self.assertTrue(ref_edges == res_edges)

    def test_mask_2_neighbours(self):
        mask = [[0, 1, 0], [1, 0, 1], [0, 1, 0]]

        res = hg.mask_2_neighbours(mask)
        ref = ((-1, 0), (0, -1), (0, 1), (1, 0))
        self.assertTrue(set(ref) == set(tuple(map(tuple, res))))

        center = [1, 1]
        res = hg.mask_2_neighbours(mask, center)
        ref = ((-1, 0), (0, -1), (0, 1), (1, 0))
        self.assertTrue(set(ref) == set(tuple(map(tuple, res))))

        center = [2, 1]
        res = hg.mask_2_neighbours(mask, center)
        ref = ((-2, 0), (-1, -1), (-1, 1), (0, 0))
        self.assertTrue(set(ref) == set(tuple(map(tuple, res))))

        mask = [[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]
        res = hg.mask_2_neighbours(mask)
        ref = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
        self.assertTrue(set(ref) == set(tuple(map(tuple, res))))

    def test_get_nd_regular_graph(self):
        mask = [[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]
        neighbours = hg.mask_2_neighbours(mask)
        shape = (2, 3, 2)
        graph = hg.get_nd_regular_graph(shape, neighbours)

        self.assertTrue(graph.num_vertices() == 12)

        ref_edges = set(((0, 1), (0, 2), (0, 6), (1, 3), (1, 7), (2, 3), (2, 4), (2, 8), (3, 5), (3, 9), (4, 5),
                         (4, 10), (5, 11), (6, 7), (6, 8), (7, 9), (8, 9), (8, 10), (9, 11), (10, 11)))
        res_edges = set(zip(*graph.edge_list()))

        self.assertTrue(ref_edges == res_edges)

    def test_match_pixels_image_2d_empty(self):
        im1 = np.asarray([[1, 0, 0, 0],
                          [0, 0, 0, 0]])
        im2 = np.asarray([[0, 0, 0, 1],
                          [0, 0, 0, 0]])

        sources, targets = hg.match_pixels_image_2d(im1, im2, 1.3, "absolute")

        self.assertTrue(len(sources) == 0)
        self.assertTrue(len(targets) == 0)

    def test_match_pixels_image_2d(self):
        im1 = np.asarray([[1, 0, 0, 1],
                          [0, 0, 0, 1]])
        im2 = np.asarray([[0, 0, 0, 1],
                          [0, 0, 1, 0]])

        sources, targets = hg.match_pixels_image_2d(im1, im2, 1.3, "absolute")

        ref_edges = set(((3, 3), (7, 6)))
        for e in zip(sources, targets):
            e = tuple(e)
            self.assertTrue(e in ref_edges)
            ref_edges.remove(e)
        self.assertEqual(len(ref_edges), 0)

    def test_match_pixels_image_2d_2(self):
        im1 = np.asarray([[1, 0, 0, 1, 1], #3, 2;  4, 3
                          [0, 0, 0, 1, 0], #8, 7
                          [0, 0, 0, 1, 0], #13, 12
                          [0, 0, 1, 1, 1]]) #17, 17; 18,18; 19, 14
        im2 = np.asarray([[0, 0, 1, 1, 0],
                          [0, 0, 1, 0, 0],
                          [0, 0, 1, 0, 1],
                          [1, 1, 1, 1, 0]])

        sources, targets = hg.match_pixels_image_2d(im1, im2, 1.3, "absolute")
        ref_edges = set(((3, 2), (4, 3), (8, 7), (13, 12), (17, 17), (18, 18), (19, 14)))
        for e in zip(sources, targets):
            e = tuple(e)
            self.assertTrue(e in ref_edges)
            ref_edges.remove(e)
        self.assertEqual(len(ref_edges), 0)

    def test_match_pixels_image_2d_distance_zero(self):
        # every matchable pair is at distance 0
        cases = {
            "single pixel": "im1 = np.ones((1, 1)); im2 = im1; args = ()",
            "2x2 square": "im1 = np.ones((2, 2)); im2 = im1; args = ()",
            "3x3 centre": "im1 = np.zeros((3, 3)); im1[1, 1] = 1; im2 = im1; args = (1, 'absolute')",
        }
        for name, setup in cases.items():
            code = setup + "\n" \
                   "sources, targets = hg.match_pixels_image_2d(im1, im2, *args)\n" \
                   "assert sorted(sources.tolist()) == sorted(np.flatnonzero(im1).tolist())\n" \
                   "assert np.array_equal(sources, targets)\n" \
                   "print('ok')"
            result = _run_isolated(code)
            self.assertEqual(result.returncode, 0, msg=(name, result.stderr))
            self.assertEqual(result.stdout.strip(), "ok", msg=name)

    def test_match_pixels_image_2d_random(self):
        code = "rng = np.random.default_rng(1)\n" \
               "im1 = rng.random((60, 60)) < 0.15\n" \
               "im2 = im1.copy()\n" \
               "im2[rng.random((60, 60)) < 0.2] ^= True\n" \
               "sources, targets = hg.match_pixels_image_2d(im1, im2)\n" \
               "assert len(sources) == len(targets) > 0\n" \
               "assert len(np.unique(sources)) == len(sources) and len(np.unique(targets)) == len(targets)\n" \
               "assert np.all(im1.ravel()[sources]) and np.all(im2.ravel()[targets])\n" \
               "sources, targets = hg.match_pixels_image_2d(im1, im1)\n" \
               "assert sorted(zip(sources.tolist(), targets.tolist())) == " \
               "[(i, i) for i in np.flatnonzero(im1).tolist()]\n" \
               "print('ok')"
        result = _run_isolated(code)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")

    def test_match_pixels_image_2d_outlier_cost(self):
        # a horizontal line of n pixels, and the same line shifted by one pixel
        n = 1001
        im1 = np.zeros((1, n + 1))
        im1[0, :n] = 1
        im2 = np.zeros((1, n + 1))
        im2[0, 1:] = 1

        # Leaving a pixel of each image unmatched costs 1000 * max_distance = 1000. Matching every pixel of im1 to
        # its right neighbour costs n * 1 = 1001, more than leaving the two extremities unmatched and matching the
        # other pixels at distance 0: the matching is not of maximum cardinality, by design.
        sources, targets = hg.match_pixels_image_2d(im1, im2, 1, "absolute")
        self.assertEqual(len(sources), n - 1)
        self.assertTrue(np.array_equal(sources, targets))
        self.assertEqual(sorted(sources.tolist()), list(range(1, n)))

        # same matchable pairs, but leaving the two extremities unmatched now costs 1000 * 1.2 = 1200 > 1001
        sources, targets = hg.match_pixels_image_2d(im1, im2, 1.2, "absolute")
        self.assertEqual(len(sources), n)
        self.assertEqual(sorted(zip(sources.tolist(), targets.tolist())), [(i, i + 1) for i in range(n)])


if __name__ == '__main__':
    unittest.main()
