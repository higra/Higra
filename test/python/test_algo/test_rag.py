############################################################################
# Copyright ESIEE Paris (2018)                                             #
#                                                                          #
# Contributor(s) : Benjamin Perret                                         #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

import unittest
import numpy as np
import higra as hg


class TestRag(unittest.TestCase):

    @staticmethod
    def get_rag():
        g = hg.get_4_adjacency_graph((4, 4))
        vertex_labels = np.asarray((1, 1, 5, 5,
                                    1, 1, 5, 5,
                                    1, 1, 3, 3,
                                    1, 1, 10, 10))

        return hg.make_region_adjacency_graph_from_labelisation(g, vertex_labels)

    def test_make_rag(self):
        rag = TestRag.get_rag()

        detail = hg.CptRegionAdjacencyGraph.construct(rag)
        vertex_map = detail["vertex_map"]
        edge_map = detail["edge_map"]

        self.assertTrue(rag.num_vertices() == 4)
        self.assertTrue(rag.num_edges() == 5)

        expected_edges = ((0, 1), (1, 2), (0, 2), (2, 3), (0, 3))

        i = 0
        for e in rag.edges():
            self.assertTrue((e[0], e[1]) == expected_edges[i])
            i += 1

        expected_vertex_map = np.asarray((0, 0, 1, 1,
                                          0, 0, 1, 1,
                                          0, 0, 2, 2,
                                          0, 0, 3, 3))
        self.assertTrue(np.allclose(vertex_map, expected_vertex_map))

        iv = -1
        expected_edge_map = np.asarray((iv, iv, 0, iv, iv, iv, iv,
                                        iv, iv, 0, iv, iv, 1, 1,
                                        iv, iv, 2, iv, iv, 3, 3,
                                        iv, 4, iv))
        self.assertTrue(np.allclose(edge_map, expected_edge_map))

    def test_make_rag_from_graph_cut(self):
        g = hg.get_4_adjacency_graph((4, 4))
        edge_weights = np.asarray((0, 0, 1, 0, 0, 0, 0,
                                         0, 0, 1, 0, 0, 1, 1,
                                         0, 0, 1, 0, 0, 1, 1,
                                         0, 1, 0))

        rag = hg.make_region_adjacency_graph_from_graph_cut(g, edge_weights)
        detail = hg.CptRegionAdjacencyGraph.construct(rag)
        vertex_map = detail["vertex_map"]
        edge_map = detail["edge_map"]

        self.assertTrue(rag.num_vertices() == 4)
        self.assertTrue(rag.num_edges() == 5)

        expected_edges = ((0, 1), (1, 2), (0, 2), (2, 3), (0, 3))

        i = 0
        for e in rag.edges():
            self.assertTrue((e[0], e[1]) == expected_edges[i])
            i += 1

        expected_vertex_map = np.asarray((0, 0, 1, 1,
                                          0, 0, 1, 1,
                                          0, 0, 2, 2,
                                          0, 0, 3, 3))
        self.assertTrue(np.allclose(vertex_map, expected_vertex_map))

        iv = -1
        expected_edge_map = np.asarray((iv, iv, 0, iv, iv, iv, iv,
                                        iv, iv, 0, iv, iv, 1, 1,
                                        iv, iv, 2, iv, iv, 3, 3,
                                        iv, 4, iv))
        self.assertTrue(np.allclose(edge_map, expected_edge_map))

    def test_back_project_vertex(self):
        rag = TestRag.get_rag()

        rag_vertex_weights = np.asarray((5, 7, 1, 3))
        vertex_weights = hg.rag_back_project_vertex_weights(rag, rag_vertex_weights)
        expected_vertex_weights = np.asarray(((5, 5, 7, 7),
                                              (5, 5, 7, 7),
                                              (5, 5, 1, 1),
                                              (5, 5, 3, 3)))
        self.assertTrue(np.allclose(vertex_weights, expected_vertex_weights))

    def test_back_project_edge(self):
        rag = TestRag.get_rag()

        rag_edge_weights = np.asarray((5, 7, 1, 3, 2))
        edge_weights = hg.rag_back_project_edge_weights(rag, rag_edge_weights)
        iv = 0
        expected_edge_weights = np.asarray((iv, iv, 5, iv, iv, iv, iv,
                                            iv, iv, 5, iv, iv, 7, 7,
                                            iv, iv, 1, iv, iv, 3, 3,
                                            iv, 2, iv))
        self.assertTrue(np.allclose(edge_weights, expected_edge_weights))

    def test_back_project_weights_invalid_inputs(self):
        rag_map = np.asarray((0, -1, 1), dtype=np.int64)
        with self.assertRaises(RuntimeError):
            hg.cpp._rag_back_project_weights(rag_map, np.asarray(1.0))
        for bad in (2, 1000000, -2):
            bad_map = np.asarray((0, bad, 1), dtype=np.int64)
            with self.assertRaises(RuntimeError):
                hg.cpp._rag_back_project_weights(bad_map, np.asarray((5., 7.)))
            with self.assertRaises(RuntimeError):
                hg.cpp._rag_back_project_weights(bad_map, np.asarray(((5., 1.), (7., 2.))))

    def test_accumulate_vertex(self):
        rag = TestRag.get_rag()
        vertex_weights = np.ones((16,))

        rag_vertex_weights = hg.rag_accumulate_on_vertices(rag, hg.Accumulators.sum, vertex_weights)

        expected_rag_vertex_weights = (8, 4, 2, 2)

        self.assertTrue(np.allclose(rag_vertex_weights, expected_rag_vertex_weights))

    def test_accumulate_edge(self):
        rag = TestRag.get_rag()
        edge_weights = np.ones((24,))

        rag_edge_weights = hg.rag_accumulate_on_edges(rag, hg.Accumulators.sum, edge_weights)

        expected_rag_edge_weights = (2, 2, 1, 2, 1)

        self.assertTrue(np.allclose(rag_edge_weights, expected_rag_edge_weights))

    def test_project_rag_regions(self):
        fine_labels = np.asarray((0, 1, 2, 3, 4, 2, 3, 4, 2), dtype=np.int32)
        coarse_labels = np.asarray((0, 1, 1, 0, 2, 2, 0, 2, 2), dtype=np.int32)

        map = hg.project_fine_to_coarse_labelisation(fine_labels, coarse_labels)

        ref_map = np.asarray((0, 1, 2, 0, 2), dtype=np.int32)
        self.assertTrue(np.all(map == ref_map))

    def test_make_rag_from_labelisation_float_labels(self):
        g = hg.get_4_adjacency_graph((2, 4))
        labels = np.asarray((0, 0, 256, 256, 128, 128, 1, 1), dtype=np.int64)
        ref = hg.make_region_adjacency_graph_from_labelisation(g, labels)
        self.assertTrue(ref.num_vertices() == 4)
        for dtype in (np.float32, np.float64):
            rag = hg.make_region_adjacency_graph_from_labelisation(g, labels.astype(dtype))
            self.assertTrue(rag.num_vertices() == ref.num_vertices())
            self.assertTrue(np.all(hg.CptRegionAdjacencyGraph.get_vertex_map(rag) ==
                                   hg.CptRegionAdjacencyGraph.get_vertex_map(ref)))
        for bad in (0.5, np.nan):
            float_labels = labels.astype(np.float64)
            float_labels[0] = bad
            with self.assertRaisesRegex(ValueError, "vertex_labels"):
                hg.make_region_adjacency_graph_from_labelisation(g, float_labels)
        with self.assertRaisesRegex(TypeError, "vertex_labels"):
            hg.make_region_adjacency_graph_from_labelisation(g, labels.astype(np.complex128))


if __name__ == '__main__':
    unittest.main()
