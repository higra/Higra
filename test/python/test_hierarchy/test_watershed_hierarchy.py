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


class TestWatershedHierarchy(unittest.TestCase):

    def test_watershed_hierarchy_by_attribute(self):
        g = hg.get_4_adjacency_graph((1, 19))
        edge_weights = np.asarray((0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0))
        # watershed hierarchy by area...
        t, altitudes = hg.watershed_hierarchy_by_attribute(g, edge_weights, lambda tree, _: hg.attribute_area(tree))

        ref_parents = np.asarray((
            19, 19, 20, 20, 20, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 23, 23, 23, 24, 24, 25,
            26, 26, 25, 27, 27, 27), dtype=np.int64)
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 5))

        self.assertTrue(hg.test_tree_isomorphism(t, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))

    def test_watershed_hierarchy_by_attribute_invalid_result(self):
        g = hg.get_4_adjacency_graph((3, 4))
        edge_weights = np.arange(g.num_edges(), dtype=np.float64) % 5

        def returning(f):
            return lambda tree, _: f(hg.attribute_area(tree))

        invalid_results = (
            lambda area: None,
            lambda area: 1.0,
            lambda area: area[:-1],
            lambda area: np.concatenate((area, [1.])),
            lambda area: np.zeros(0),
            lambda area: np.stack((area, area), axis=1),
        )
        for invalid_result in invalid_results:
            with self.assertRaisesRegex(RuntimeError, "attribute function"):
                hg.watershed_hierarchy_by_attribute(g, edge_weights, returning(invalid_result))

        # valid results are still accepted after the errors above
        t, altitudes = hg.watershed_hierarchy_by_attribute(g, edge_weights, returning(lambda area: area))
        t_list, altitudes_list = hg.watershed_hierarchy_by_attribute(
            g, edge_weights, returning(lambda area: area.astype(np.int64).tolist()))
        self.assertTrue(np.all(t.parents() == t_list.parents()))
        self.assertTrue(np.all(altitudes == altitudes_list))

    def test_watershed_hierarchy_by_minima_ordering(self):
        g = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))
        # same as dynamics
        minima_ranking = np.asarray((2, 2, 0, 3, 3, 1, 1), dtype=np.uint64)
        minima_altitudes = np.asarray((0, 2, 3, 10), dtype=np.float64)

        t, altitudes = hg.watershed_hierarchy_by_minima_ordering(g, edge_weights, minima_ranking, minima_altitudes)

        ref_parents = np.asarray((7, 7, 8, 8, 8, 9, 9, 11, 10, 10, 11, 11))
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3))

        self.assertTrue(hg.CptHierarchy.validate(t))
        self.assertTrue(hg.test_tree_isomorphism(t, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))

        # binary watershed hierarchy
        t, altitudes = hg.watershed_hierarchy_by_minima_ordering(g, edge_weights, minima_ranking, minima_altitudes=None, canonize_tree=False)

        ref_parents = np.asarray((8, 8, 9, 7, 7, 10, 10,
                                  9, 12, 11, 11, 12, 12))
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 1, 2))
        self.assertTrue(hg.CptBinaryHierarchy.validate(t))
        self.assertTrue(hg.test_tree_isomorphism(t, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))

    def test_watershed_hierarchy_by_area(self):
        g = hg.get_4_adjacency_graph((1, 19))
        edge_weights = np.asarray((0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0))

        tree, altitudes = hg.watershed_hierarchy_by_area(g, edge_weights)

        ref_parents = np.asarray((19, 19, 20, 20, 20, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 23, 23, 23, 24,
                                  24, 25, 26, 26, 25, 27, 27, 27), dtype=np.int64)
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 5))

        self.assertTrue(hg.CptHierarchy.validate(tree))
        self.assertTrue(hg.test_tree_isomorphism(tree, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))

        # binary watershed hierarchy
        tree, altitudes = hg.watershed_hierarchy_by_area(g, edge_weights, canonize_tree=False)

        ref_parents = np.asarray((19, 19, 20, 20, 21, 22, 22, 23, 24, 25, 26, 27, 27, 28, 29, 30, 31, 31, 32,
                                  33, 21, 33, 23, 24, 25, 26, 34, 28, 29, 30, 35, 32, 35, 34, 36, 36, 36), dtype=np.int64)
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 3, 5))

        self.assertTrue(hg.CptBinaryHierarchy.validate(tree))
        self.assertTrue(hg.test_tree_isomorphism(tree, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))

    def test_watershed_hierarchy_by_dynamics(self):
        g = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))

        tree, altitudes = hg.watershed_hierarchy_by_dynamics(g, edge_weights)

        ref_parents = np.asarray((7, 7, 8, 8, 8, 9, 9, 11, 10, 10, 11, 11))
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3))

        self.assertTrue(hg.test_tree_isomorphism(tree, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))

    def test_watershed_hierarchy_by_number_of_parents(self):
        graph = hg.get_4_adjacency_graph((3, 3))
        edge_weights = np.asarray((0, 0, 1, 3, 0, 4, 2, 4, 1, 3, 4, 0))

        tree, altitudes = hg.watershed_hierarchy_by_number_of_parents(graph, edge_weights)

        ref_parents = np.asarray((11, 11, 9, 11, 10, 9, 11, 10, 10, 12, 13, 12, 13, 13))
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 2.))

        self.assertTrue(hg.test_tree_isomorphism(tree, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))

    def test_watershed_hierarchy_by_volume(self):
        g = hg.get_4_adjacency_graph((1, 7))
        edge_weights = np.asarray((1, 4, 1, 0, 10, 8))

        tree, altitudes = hg.watershed_hierarchy_by_volume(g, edge_weights)

        ref_parents = np.asarray((7, 7, 8, 8, 8, 9, 9, 11, 10, 10, 11, 11))
        ref_tree = hg.Tree(ref_parents)
        ref_altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 6))

        self.assertTrue(hg.test_tree_isomorphism(tree, ref_tree))
        self.assertTrue(np.allclose(altitudes, ref_altitudes))


    def test_watershed_hierarchies_one_vertex_graph(self):
        for graph in (hg.UndirectedGraph(1), hg.get_4_adjacency_graph((1, 1))):
            edge_weights = np.zeros((0,))
            for canonize_tree in (True, False):
                results = (
                    hg.watershed_hierarchy_by_area(graph, edge_weights, canonize_tree=canonize_tree),
                    hg.watershed_hierarchy_by_volume(graph, edge_weights, canonize_tree=canonize_tree),
                    hg.watershed_hierarchy_by_dynamics(graph, edge_weights, canonize_tree=canonize_tree),
                    hg.watershed_hierarchy_by_number_of_parents(graph, edge_weights, canonize_tree=canonize_tree),
                    hg.watershed_hierarchy_by_attribute(graph, edge_weights, lambda t, a: hg.attribute_area(t),
                                                        canonize_tree=canonize_tree),
                    hg.watershed_hierarchy_by_minima_ordering(graph, edge_weights, np.asarray((1,)),
                                                              canonize_tree=canonize_tree),
                )
                for tree, altitudes in results:
                    np.testing.assert_array_equal(tree.parents(), (0,))
                    np.testing.assert_array_equal(altitudes, (0,))

    def assert_binary_hierarchy_mst(self, graph, tree):
        # each non-leaf node is created by an edge of graph linking two of its descendants, and these edges form a
        # minimum spanning tree of graph attached to the tree
        self.assertTrue(hg.CptBinaryHierarchy.validate(tree))
        num_leaves = tree.num_leaves()
        mst_edge_map = tree.mst_edge_map
        self.assertEqual(mst_edge_map.size, tree.num_vertices() - num_leaves)
        sources, targets = graph.edge_list()
        nodes = tree.lowest_common_ancestor(sources[mst_edge_map], targets[mst_edge_map])
        np.testing.assert_array_equal(nodes, np.arange(num_leaves, tree.num_vertices()))

        mst = tree.mst
        self.assertEqual(mst.num_vertices(), graph.num_vertices())
        self.assertEqual(mst.num_edges(), graph.num_vertices() - 1)
        np.testing.assert_array_equal(hg.CptMinimumSpanningTree.get_edge_map(mst), mst_edge_map)
        self.assertTrue(hg.CptMinimumSpanningTree.get_base_graph(mst) is graph)
        mst_sources, mst_targets = mst.edge_list()
        np.testing.assert_array_equal(mst_sources, sources[mst_edge_map])
        np.testing.assert_array_equal(mst_targets, targets[mst_edge_map])

    def test_watershed_hierarchies_binary_mst(self):
        graph = hg.get_4_adjacency_graph((3, 3))
        edge_weights = np.asarray((0, 0, 1, 3, 0, 4, 2, 4, 1, 3, 4, 0))
        graph2 = hg.get_4_adjacency_graph((4, 5))
        edge_weights2 = np.asarray((3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3,
                                    2, 7, 9), dtype=np.float64)
        for g, w in ((graph, edge_weights), (graph2, edge_weights2)):
            functions = (
                lambda: hg.watershed_hierarchy_by_area(g, w, canonize_tree=False),
                lambda: hg.watershed_hierarchy_by_area(g, w, np.arange(1, g.num_vertices() + 1),
                                                       canonize_tree=False),
                lambda: hg.watershed_hierarchy_by_volume(g, w, canonize_tree=False),
                lambda: hg.watershed_hierarchy_by_dynamics(g, w, canonize_tree=False),
                lambda: hg.watershed_hierarchy_by_number_of_parents(g, w, canonize_tree=False),
                lambda: hg.watershed_hierarchy_by_attribute(g, w, lambda t, a: hg.attribute_area(t),
                                                            canonize_tree=False),
            )
            for f in functions:
                tree, altitudes = f()
                self.assert_binary_hierarchy_mst(g, tree)

        # the minima are {0, 1, 3}, {2, 5} and {7, 8}: one vertex of each minimum is given its rank
        minima_ranks = np.zeros(graph.num_vertices(), dtype=np.uint64)
        minima_ranks[[0, 2, 7]] = (3, 1, 2)
        tree, altitudes = hg.watershed_hierarchy_by_minima_ordering(graph, edge_weights, minima_ranks,
                                                                    canonize_tree=False)
        self.assert_binary_hierarchy_mst(graph, tree)

    def test_watershed_hierarchies_binary_filtering(self):
        graph = hg.get_4_adjacency_graph((4, 5))
        edge_weights = np.asarray((3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3,
                                   2, 7, 9), dtype=np.float64)
        size_threshold = 3
        functions = (hg.watershed_hierarchy_by_area, hg.watershed_hierarchy_by_volume,
                     hg.watershed_hierarchy_by_dynamics)
        for f in functions:
            # filtering uses the minimum spanning tree attached to the binary hierarchy
            tree, altitudes = f(graph, edge_weights, canonize_tree=False)
            filtered_tree, filtered_altitudes = hg.filter_small_nodes_from_tree(tree, altitudes, size_threshold)
            labels = hg.labelisation_horizontal_cut_from_threshold(filtered_tree, filtered_altitudes, 0)
            self.assertTrue(np.all(np.unique(labels, return_counts=True)[1] >= size_threshold))

if __name__ == '__main__':
    unittest.main()
