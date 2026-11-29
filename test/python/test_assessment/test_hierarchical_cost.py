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


def dendrogram_purity_naif(tree, leaf_labels):
    from itertools import combinations

    tree.lowest_common_ancestor_preprocess()
    area = hg.attribute_area(tree)
    max_label = np.max(leaf_labels)
    label_histo = np.zeros((tree.num_leaves(), max_label + 1), dtype=np.int64)
    label_histo[np.arange(tree.num_leaves()), leaf_labels] = 1
    label_histo = hg.accumulate_sequential(tree, label_histo, hg.Accumulators.sum)
    class_purity = label_histo / area[:, None]

    count = 0
    total = 0
    for label in set(leaf_labels):
        same = leaf_labels == label
        same_indices, = same.nonzero()

        if len(same_indices) < 2:
            continue

        pairs = list(combinations(same_indices, 2))
        count += len(pairs)

        pairs = np.asarray(pairs, dtype=np.int64)
        lcas = tree.lowest_common_ancestor(pairs[:, 0], pairs[:, 1])
        total += np.sum(class_purity[lcas, label])

    return total / count


class TestHierarchicalCost(unittest.TestCase):

    def test_dendrogram_purity(self):
        tree = hg.Tree((5, 5, 6, 7, 7, 6, 8, 8, 8))
        labels = np.asarray((1, 1, 0, 1, 0), dtype=np.int32)
        p = hg.dendrogram_purity(tree, labels)
        self.assertTrue(p == 0.65)

        tree = hg.Tree((5, 5, 5, 6, 6, 7, 7, 7))
        labels = np.asarray((1, 1, 0, 1, 0), dtype=np.int32)
        p = hg.dendrogram_purity(tree, labels)
        self.assertTrue(np.allclose(p, 0.5666666666666667))

    def test_dendrogram_purity_random(self):
        g = hg.get_4_adjacency_graph((10, 10))
        np.random.seed(42)
        for i in range(5):
            ew = np.random.randint(0, 20, g.num_edges())
            tree, _ = hg.quasi_flat_zone_hierarchy(g, ew)
            labels = np.random.randint(0, 10, (100,))
            v1 = hg.dendrogram_purity(tree, labels)
            v2 = dendrogram_purity_naif(tree, labels)
            self.assertTrue(np.allclose(v1, v2))

    def test_dendrogram_purity_large_labels(self):
        g = hg.get_4_adjacency_graph((10, 10))
        np.random.seed(7)
        tree, _ = hg.quasi_flat_zone_hierarchy(g, np.random.randint(0, 20, g.num_edges()))
        labels = np.random.randint(0, 10, (100,), dtype=np.int64)
        ref = hg.dendrogram_purity(tree, labels)
        for sparse in (labels + 10 ** 12, labels * 2 ** 59, labels * 7):
            self.assertTrue(np.isclose(hg.dendrogram_purity(tree, sparse), ref, rtol=1e-14))
        self.assertTrue(np.isclose(dendrogram_purity_naif(tree, labels * 7), ref, rtol=1e-14))

    def test_dendrogram_purity_negative_labels(self):
        tree = hg.Tree((5, 5, 6, 7, 7, 6, 8, 8, 8))
        # -1 must not be confused with the largest label
        for labels in ((1, 1, 0, 1, -1), (-1, -1, -1, -1, -1)):
            with self.assertRaises(ValueError):
                hg.dendrogram_purity(tree, np.asarray(labels, dtype=np.int32))

    def test_dasgupta_cost(self):
        g = hg.get_4_adjacency_graph((3, 3))
        edge_weights = np.asarray((1, 7, 3, 7, 1, 1, 6, 5, 6, 4, 1, 2))
        tree, _ = hg.bpt_canonical(g, edge_weights)

        cost = hg.dasgupta_cost(tree, edge_weights)

        ref_cost = 2 / 1 + 4 / 3 + 9 / 7 + 9 / 7 + 2 / 1 + 2 / 1 + 9 / 5 + 9 / 6 + 9 / 6 + 7 / 4 + 2 / 1 + 3 / 2
        self.assertTrue(np.isclose(cost, ref_cost))

        edge_weights = 1 / edge_weights

        cost = hg.dasgupta_cost(tree, edge_weights, mode="similarity")

        self.assertTrue(np.isclose(cost, ref_cost))

    def test_tree_sampling_divergence(self):
        g = hg.get_4_adjacency_graph((3, 3))
        edge_weights = np.asarray((0, 6, 2, 6, 0, 0, 5, 4, 5, 3, 2, 2))
        tree, altitudes = hg.quasi_flat_zone_hierarchy(g, edge_weights)

        cost = hg.tree_sampling_divergence(tree, edge_weights)

        p = [0., 0., 0., 0.05714286, 0.11428571, 0.08571429, 0.74285714]
        q = [0.01959184, 0.00571429, 0.06734694, 0.05142857, 0.05836735, 0.19714286, 0.46693878]

        ref_cost = p[3] * np.log(p[3] / q[3]) + p[4] * np.log(p[4] / q[4]) + p[5] * np.log(p[5] / q[5]) + p[6] * np.log(
            p[6] / q[6])
        self.assertTrue(np.isclose(cost, ref_cost))
