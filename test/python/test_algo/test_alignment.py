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


class TestAlignement(unittest.TestCase):

    def test_hierarchy_alignement(self):
        g = hg.get_4_adjacency_graph((3, 3))
        fine_labels = np.asarray((0, 1, 2, 3, 4, 2, 3, 4, 2), dtype=np.int32)

        aligner = hg.HierarchyAligner.from_labelisation(g, fine_labels)

        t = hg.Tree(np.asarray((9, 10, 10, 9, 11, 11, 9, 11, 11, 13, 12, 12, 13, 13), dtype=np.int64))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2), dtype=np.int32)

        sm = aligner.align_hierarchy(t, altitudes)
        sm_k = hg.graph_4_adjacency_2_khalimsky(g, sm, (3, 3))

        sm_coarse = np.asarray((2, 0, 0, 1, 1, 2, 0, 0, 0, 0, 2, 0), dtype=np.int32)

        sm2 = aligner.align_hierarchy(g, sm_coarse)
        sm2_k = hg.graph_4_adjacency_2_khalimsky(g, sm2, (3, 3))

        sm_k_ref = np.asarray(((0, 2, 0, 1, 0),
                               (0, 2, 1, 1, 0),
                               (0, 2, 0, 0, 0),
                               (0, 2, 0, 0, 0),
                               (0, 2, 0, 0, 0)), dtype=np.int32)

        self.assertTrue(np.all(sm_k == sm_k_ref))
        self.assertTrue(np.all(sm2_k == sm_k_ref))

    def test_align_hierarchies(self):
        g = hg.get_4_adjacency_graph((3, 3))
        fine_labels = np.asarray((0, 1, 2, 3, 4, 2, 3, 4, 2), dtype=np.int32)

        t = hg.Tree(np.asarray((9, 10, 10, 9, 11, 11, 9, 11, 11, 13, 12, 12, 13, 13), dtype=np.int64))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2), dtype=np.int32)

        t2 = hg.Tree(np.asarray((4, 3, 3, 4, 4), dtype=np.int64))
        rag = hg.make_region_adjacency_graph_from_labelisation(g, np.asarray((0, 1, 1,
                                                                              0, 2, 2,
                                                                              0, 2, 2)))
        hg.CptHierarchy.link(t2, rag)
        altitudes2 = np.asarray((0, 0, 0, 1, 2), dtype=np.int32)
        sm_coarse = np.asarray((2, 0, 0, 1, 1, 2, 0, 0, 0, 0, 2, 0), dtype=np.int32)

        sm_coarse_rag = np.asarray((2, 1, 2), dtype=np.int32)

        sm_k_ref = np.asarray(((0, 2, 0, 1, 0),
                               (0, 2, 1, 1, 0),
                               (0, 2, 0, 0, 0),
                               (0, 2, 0, 0, 0),
                               (0, 2, 0, 0, 0)), dtype=np.int32)

        # test only one:
        res = hg.align_hierarchies(g, fine_labels, (t, altitudes))
        res_k = hg.graph_4_adjacency_2_khalimsky(g, res, (3, 3))
        self.assertTrue(np.all(res_k == sm_k_ref))

        res = hg.align_hierarchies(g, fine_labels, (t2, altitudes2))
        res_k = hg.graph_4_adjacency_2_khalimsky(g, res, (3, 3))
        self.assertTrue(np.all(res_k == sm_k_ref))

        res = hg.align_hierarchies(g, fine_labels, (g, sm_coarse))
        res_k = hg.graph_4_adjacency_2_khalimsky(g, res, (3, 3))
        self.assertTrue(np.all(res_k == sm_k_ref))

        res = hg.align_hierarchies(g, fine_labels, (rag, sm_coarse_rag))
        res_k = hg.graph_4_adjacency_2_khalimsky(g, res, (3, 3))
        self.assertTrue(np.all(res_k == sm_k_ref))

        # test several
        res_all = hg.align_hierarchies(g, fine_labels,
                                       ((t2, altitudes2), (g, sm_coarse), (t, altitudes), (rag, sm_coarse_rag)))
        for res in res_all:
            res_k = hg.graph_4_adjacency_2_khalimsky(g, res, (3, 3))
            self.assertTrue(np.all(res_k == sm_k_ref))

    def test_project_fine_to_coarse_labelisation_ties(self):
        labelisation_fine = np.asarray((0, 0, 1, 1, 2, 2, 3, 3))
        labelisation_coarse = np.asarray((1, 0, 0, 1, 2, 2, 1, 0))
        # ties are resolved in favor of the smallest coarse label
        res = hg.project_fine_to_coarse_labelisation(labelisation_fine, labelisation_coarse)
        self.assertTrue(np.all(res == (0, 0, 2, 0)))
        # fine region 4 is empty
        res = hg.project_fine_to_coarse_labelisation(labelisation_fine, labelisation_coarse, 5, 4)
        self.assertTrue(np.all(res == (0, 0, 2, 0, 0)))

    def test_project_fine_to_coarse_labelisation_empty(self):
        for dtype in (np.uint8, np.uint32, np.uint64):
            empty = np.zeros(0, dtype)
            # one region for empty unsigned labelisations
            res = hg.project_fine_to_coarse_labelisation(empty, empty)
            self.assertTrue(np.array_equal(res, (0,)))
            res = hg.project_fine_to_coarse_labelisation(empty, empty, 2, 3)
            self.assertTrue(np.array_equal(res, (0, 0)))

        for dtype in (np.int8, np.int32, np.int64):
            empty = np.zeros(0, dtype)
            with self.assertRaises(RuntimeError):
                hg.project_fine_to_coarse_labelisation(empty, empty)
            with self.assertRaises(RuntimeError):
                hg.project_fine_to_coarse_labelisation(empty, empty, 2)
            res = hg.project_fine_to_coarse_labelisation(empty, empty, 2, 3)
            self.assertTrue(np.array_equal(res, (0, 0)))

        labelisation_fine = np.asarray((0, 1, 1, 2, 2, 2, 3, 3, 3, 3))
        labelisation_coarse = np.asarray((0, 0, 1, 1, 1, 0, 2, 2, 1, 2))
        for dtype in (np.uint8, np.int64):
            res = hg.project_fine_to_coarse_labelisation(labelisation_fine.astype(dtype),
                                                         labelisation_coarse.astype(dtype))
            self.assertTrue(np.array_equal(res, (0, 0, 1, 2)))

    def test_project_fine_to_coarse_labelisation_invalid_labels(self):
        for dtype in (np.int8, np.int32, np.int64):
            for fine, coarse in (((-1, -1), (0, 0)),
                                 ((0, -1), (0, 0)),
                                 ((0, 0), (-1, -1)),
                                 ((0, 0), (0, -1))):
                with self.assertRaises(RuntimeError):
                    hg.project_fine_to_coarse_labelisation(np.asarray(fine, dtype), np.asarray(coarse, dtype))

        for dtype in (np.uint8, np.int64):
            fine = np.asarray((0, 1), dtype)
            coarse = np.asarray((0, 0), dtype)
            with self.assertRaises(RuntimeError):
                hg.project_fine_to_coarse_labelisation(fine, coarse, 1)
            with self.assertRaises(RuntimeError):
                hg.project_fine_to_coarse_labelisation(coarse, fine, 0, 1)
            res = hg.project_fine_to_coarse_labelisation(fine, coarse, 3, 1)
            self.assertTrue(np.array_equal(res, (0, 0, 0)))

    def test_alignment_float_labels(self):
        g = hg.get_4_adjacency_graph((1, 5))
        t = hg.Tree((5, 5, 6, 6, 6, 7, 7, 7))
        altitudes = np.asarray((0, 0, 0, 0, 0, 1, 2, 3), dtype=np.float64)
        labels = np.asarray((0, 0, 256, 256, 256), dtype=np.int64)
        ref = hg.align_hierarchies(g, labels, (t, altitudes))
        self.assertTrue(np.all(ref == (0, 3, 0, 0)))
        for dtype in (np.float32, np.float64):
            self.assertTrue(np.all(hg.align_hierarchies(g, labels.astype(dtype), (t, altitudes)) == ref))
            # the class method without wrapper converts floating-point labels to int64
            aligner = hg.HierarchyAligner.from_labelisation(g, labels.astype(dtype))
            self.assertTrue(np.all(aligner.align_hierarchy(t, altitudes) == ref))
        with self.assertRaisesRegex(ValueError, "vertex_labels"):
            hg.align_hierarchies(g, np.asarray((0, 0, 0.5, 1, 1)), (t, altitudes))
        with self.assertRaisesRegex(TypeError, "vertex_labels"):
            hg.align_hierarchies(g, labels.astype(np.complex128), (t, altitudes))

        fine = np.asarray((0, 1, 2, 3), dtype=np.int64)
        coarse = np.asarray((0, 0, 300, 300), dtype=np.int64)
        ref = hg.project_fine_to_coarse_labelisation(fine, coarse)
        self.assertTrue(np.all(ref == (0, 0, 300, 300)))
        for dtype in (np.float32, np.float64):
            self.assertTrue(np.all(hg.project_fine_to_coarse_labelisation(fine.astype(dtype), coarse) == ref))
            self.assertTrue(np.all(hg.project_fine_to_coarse_labelisation(fine, coarse.astype(dtype)) == ref))
        # mixed signed and unsigned labels
        self.assertTrue(np.all(hg.project_fine_to_coarse_labelisation(fine, coarse.astype(np.uint64)) == ref))
        with self.assertRaisesRegex(ValueError, "labelisation_fine"):
            hg.project_fine_to_coarse_labelisation(np.asarray((0, 1, 2.5, 3)), coarse)
        with self.assertRaisesRegex(TypeError, "labelisation_coarse"):
            hg.project_fine_to_coarse_labelisation(fine, coarse.astype(np.complex64))


if __name__ == '__main__':
    unittest.main()
