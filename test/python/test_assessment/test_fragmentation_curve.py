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


class TestFragmentationCurve(unittest.TestCase):

    def test_assess_fragmentation_curve_BCE_optimal_cut(self):
        t = hg.Tree((8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14))
        ground_truth = np.asarray((0, 0, 1, 1, 1, 2, 2, 2), dtype=np.int32)

        assesser = hg.make_assesser_fragmentation_optimal_cut(t, ground_truth, hg.OptimalCutMeasure.BCE)

        self.assertTrue(assesser.optimal_number_of_regions() == 3)
        self.assertTrue(np.isclose(assesser.optimal_score(), (2 + 4.0 / 3 + 2.5) / t.num_leaves()))

        res = assesser.fragmentation_curve()
        res_k = res.num_regions()
        res_scores = res.scores()

        ref_scores = np.asarray((2.75, 4.5, 2 + 4.0 / 3 + 2.5, 2 + 4.0 / 3 + 2, 2 + 4.0 / 3 + 4.0 / 3,
                                 2 + 4.0 / 3 + 4.0 / 3, 4, 3))
        ref_k = np.asarray((1, 2, 3, 4, 5, 6, 7, 8), dtype=np.int32)

        self.assertTrue(np.all(res_scores == (ref_scores / t.num_leaves())))
        self.assertTrue(np.all(res_k == ref_k))

        res = hg.assess_fragmentation_optimal_cut(t, ground_truth, hg.OptimalCutMeasure.BCE)
        res_k = res.num_regions()
        res_scores = res.scores()
        self.assertTrue(np.all(res_scores == (ref_scores / t.num_leaves())))
        self.assertTrue(np.all(res_k == ref_k))

    def test_assess_fragmentation_curve_BCE_optimal_cut_on_rag(self):
        vertex_map = np.asarray((0, 0, 1, 1, 2, 2, 3, 4), dtype=np.int64)
        g = hg.get_4_adjacency_graph((1, 8))
        hg.CptRegionAdjacencyGraph.link(g, None, vertex_map, np.ones((7,)))
        t = hg.Tree((6, 6, 5, 5, 7, 7, 8, 8, 8))
        hg.CptHierarchy.link(t, g)
        ground_truth = np.asarray((0, 0, 1, 1, 1, 2, 2, 2), dtype=np.int32)

        assesser = hg.make_assesser_fragmentation_optimal_cut(t, ground_truth, hg.OptimalCutMeasure.BCE)

        self.assertTrue(assesser.optimal_number_of_regions() == 3)
        self.assertTrue(np.isclose(assesser.optimal_score(), (2 + 4.0 / 3 + 2.5) / t.num_leaves()))

        res = assesser.fragmentation_curve()
        res_k = res.num_regions()
        res_scores = res.scores()

        ref_scores = np.asarray((2.75, 4.5, 2 + 4.0 / 3 + 2.5, 2 + 4.0 / 3 + 2, 2 + 4.0 / 3 + 4.0 / 3))
        ref_k = np.asarray((1, 2, 3, 4, 5), dtype=np.int32)

        self.assertTrue(np.allclose(res_scores, (ref_scores / t.num_leaves())))
        self.assertTrue(np.all(res_k == ref_k))

    def test_assess_optimal_partitions_BCE_optimal_cut(self):
        t = hg.Tree((8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14))
        ground_truth = np.asarray((0, 0, 1, 1, 1, 2, 2, 2), dtype=np.int32)

        assesser = hg.make_assesser_fragmentation_optimal_cut(t, ground_truth, hg.OptimalCutMeasure.BCE)

        optimal_partitions = [np.asarray((0, 0, 0, 0, 0, 0, 0, 0), dtype=np.int32),
                              np.asarray((0, 0, 0, 0, 1, 1, 1, 1), dtype=np.int32),
                              np.asarray((0, 0, 1, 1, 2, 2, 2, 2), dtype=np.int32),
                              np.asarray((0, 0, 1, 1, 2, 2, 2, 3), dtype=np.int32),
                              np.asarray((0, 0, 1, 1, 2, 2, 3, 4), dtype=np.int32),
                              np.asarray((0, 0, 1, 1, 2, 3, 4, 5), dtype=np.int32),
                              np.asarray((0, 0, 1, 2, 3, 4, 5, 6), dtype=np.int32),
                              np.asarray((0, 1, 2, 3, 4, 5, 6, 7), dtype=np.int32)]

        self.assertTrue(hg.is_in_bijection(optimal_partitions[2], assesser.optimal_partition()))

        for i in range(len(optimal_partitions)):
            self.assertTrue(hg.is_in_bijection(optimal_partitions[i], assesser.optimal_partition(i + 1)))

    def test_assess_fragmentation_curve_DHamming_horizontal_cut(self):
        tree = hg.Tree((11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18))

        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3))
        ground_truth = np.asarray((0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2), dtype=np.int16)

        res = hg.assess_fragmentation_horizontal_cut(tree,
                                                     altitudes,
                                                     ground_truth,
                                                     hg.PartitionMeasure.DHamming)
        res_scores = res.scores()
        res_k = res.num_regions()

        ref_scores = np.asarray((4.0, 8.0, 9.0, 10.0))
        ref_k = np.asarray((1, 3, 4, 9))

        self.assertTrue(np.allclose(res_scores, (ref_scores / tree.num_leaves())))
        self.assertTrue(np.allclose(res_k, ref_k))

    def test_assess_fragmentation_curve_all_measures_horizontal_cut(self):
        tree = hg.Tree((11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3))
        ground_truth = np.asarray((0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2), dtype=np.int16)
        # same partition with non contiguous labels (label 2 is not used)
        ground_truth_gap = np.asarray((0, 0, 0, 0, 3, 3, 3, 1, 1, 1, 1), dtype=np.int16)

        ref_k = np.asarray((1, 3, 4, 9))
        ref_scores = {hg.PartitionMeasure.BCE: (3.727272727272727, 5.666666666666666, 6.166666666666666, 3.5),
                      hg.PartitionMeasure.DHamming: (4, 8, 9, 10),
                      hg.PartitionMeasure.DCovering: (4, 6.199999999999999, 5.95, 3.366666666666667)}

        for measure, scores in ref_scores.items():
            for gt in (ground_truth, ground_truth_gap):
                res = hg.assess_fragmentation_horizontal_cut(tree, altitudes, gt, measure)
                self.assertTrue(np.allclose(res.scores() * tree.num_leaves(), scores, rtol=1e-14))
                self.assertTrue(np.all(res.num_regions() == ref_k))
                self.assertTrue(res.num_regions_ground_truth() == 3)
                self.assertTrue(np.allclose(res.num_regions_normalized(), ref_k / 3.0, rtol=1e-15))

            res = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, measure, max_regions=4)
            self.assertTrue(np.all(res.num_regions() == ref_k[:3]))
            self.assertTrue(np.allclose(res.scores() * tree.num_leaves(), scores[:3], rtol=1e-14))

    def test_horizontal_cut_altitude_types(self):
        tree = hg.Tree((11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18))
        # altitudes are not sorted by node index
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3), dtype=np.int64)
        ground_truth = np.asarray((0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2), dtype=np.int64)

        tree_rag = hg.Tree((9, 9, 9, 10, 10, 13, 12, 11, 11, 14, 13, 12, 15, 14, 15, 15))
        altitudes_rag = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 3, 1, 2, 3), dtype=np.int64)
        vertex_map = np.asarray((0, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8), dtype=np.int64)

        def check(t, alt, ref_alt, vmap=None):
            for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
                ref = hg.assess_fragmentation_horizontal_cut(t, ref_alt, ground_truth, measure, vertex_map=vmap)
                res = hg.assess_fragmentation_horizontal_cut(t, alt, ground_truth, measure, vertex_map=vmap)
                self.assertTrue(np.all(res.scores() == ref.scores()))
                self.assertTrue(np.all(res.num_regions() == ref.num_regions()))
                self.assertTrue(res.num_regions_ground_truth() == ref.num_regions_ground_truth())

        dtypes = (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
                  np.float16, np.float32, np.float64, np.longdouble, '>i8', '>u4', '>f8')
        for t, alt, vmap in ((tree, altitudes, None), (tree_rag, altitudes_rag, vertex_map)):
            for dtype in dtypes:
                check(t, alt.astype(dtype), alt, vmap)
            check(t, alt.tolist(), alt, vmap)
            check(t, alt.astype(np.float64).tolist(), alt, vmap)
            check(t, alt > 1, (alt > 1).astype(np.int64), vmap)
            # non-integral altitudes
            check(t, (alt * 0.25).astype(np.float32), alt, vmap)

        # distinct int64 altitudes that are equal once converted to float64 (spacing 4 above 2^54)
        big = np.where(altitudes > 0, altitudes + 2 ** 54, 0).astype(np.int64)
        self.assertTrue(np.unique(big.astype(np.float64)).size < np.unique(big).size)
        check(tree, big, altitudes)
        curve = hg.assess_fragmentation_horizontal_cut(tree, big, ground_truth, hg.PartitionMeasure.BCE)
        self.assertTrue(np.all(curve.num_regions() == (1, 3, 4, 9)))
        # unsigned altitudes above the int64 range
        check(tree, np.where(altitudes > 0, altitudes.astype(np.uint64) + np.uint64(2 ** 63), np.uint64(0)),
              altitudes)

        for negative in (-altitudes, -altitudes.astype(np.float32), (-altitudes).tolist()):
            with self.assertRaises(RuntimeError):
                hg.assess_fragmentation_horizontal_cut(tree, negative, ground_truth, hg.PartitionMeasure.BCE)

        for complex_altitudes in (altitudes.astype(np.complex128), altitudes.astype(np.complex64),
                                  (altitudes + 0j).tolist()):
            with self.assertRaises(TypeError):
                hg.assess_fragmentation_horizontal_cut(tree, complex_altitudes, ground_truth, hg.PartitionMeasure.BCE)

    def test_assess_fragmentation_curve_all_measures_optimal_cut_non_contiguous_labels(self):
        t = hg.Tree((8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14))
        # label 2 is not used
        ground_truth = np.asarray((0, 0, 3, 3, 3, 1, 1, 1), dtype=np.int32)

        ref_k = np.arange(1, 9)
        refs = {hg.OptimalCutMeasure.BCE: ((2.75, 4.5, 5.833333333333333, 5.333333333333333, 4.666666666666666,
                                            4.666666666666666, 4, 3), 3),
                hg.OptimalCutMeasure.DHamming: ((3, 5, 7, 7, 7, 8, 8, 8), 6),
                hg.OptimalCutMeasure.DCovering: ((3, 5, 6.333333333333333, 5.666666666666666, 4.666666666666666,
                                                 4.666666666666666, 4, 3), 3)}

        for measure, (scores, optimal_k) in refs.items():
            assesser = hg.make_assesser_fragmentation_optimal_cut(t, ground_truth, measure)
            res = assesser.fragmentation_curve()
            self.assertTrue(np.allclose(res.scores() * t.num_leaves(), scores, rtol=1e-14))
            self.assertTrue(np.all(res.num_regions() == ref_k))
            self.assertTrue(res.num_regions_ground_truth() == 3)
            self.assertTrue(np.allclose(res.num_regions_normalized(), ref_k / 3.0, rtol=1e-15))
            self.assertTrue(assesser.optimal_number_of_regions() == optimal_k)
            self.assertTrue(np.isclose(assesser.optimal_score() * t.num_leaves(), np.max(scores), rtol=1e-14))


    def test_optimal_cut_max_regions(self):
        tree = hg.Tree((8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14))
        ground_truth = np.asarray((0, 0, 1, 1, 1, 2, 2, 2), dtype=np.int32)

        with self.assertRaises(RuntimeError):
            hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE, max_regions=0)
        with self.assertRaises(RuntimeError):
            hg.assess_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE, max_regions=0)

        assesser = hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE,
                                                              max_regions=1)
        self.assertTrue(assesser.optimal_number_of_regions() == 1)
        self.assertTrue(np.isclose(assesser.optimal_score(), 2.75 / 8))
        self.assertTrue(np.all(assesser.optimal_partition(1) == assesser.optimal_partition(1)[0]))
        with self.assertRaises(RuntimeError):
            assesser.optimal_partition(2)

        # the number of explored regions is limited by the number of leaves
        assesser = hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
        self.assertTrue(np.unique(assesser.optimal_partition(8)).size == 8)
        with self.assertRaises(RuntimeError):
            assesser.optimal_partition(9)

    def test_horizontal_cut_max_regions_zero(self):
        tree = hg.Tree((11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3))
        ground_truth = np.asarray((3, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2), dtype=np.int32)
        curve = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, hg.PartitionMeasure.BCE,
                                                       max_regions=0)
        self.assertTrue(curve.scores().size == 0)
        self.assertTrue(curve.num_regions().size == 0)

    def test_fragmentation_curves_large_labels(self):
        g = hg.get_4_adjacency_graph((6, 7))
        np.random.seed(1)
        edge_weights = np.random.randint(0, 10, g.num_edges()).astype(np.float64)
        tree, altitudes = hg.bpt_canonical(g, edge_weights)

        # labels are the indices of the nodes of a horizontal cut (non contiguous)
        cut = hg.HorizontalCutExplorer(tree, altitudes).horizontal_cut_from_num_regions(6)
        ground_truth = cut.labelisation_leaves(tree).astype(np.int64).ravel()
        unique_labels, compact = np.unique(ground_truth, return_inverse=True)
        compact = compact.ravel()
        num_regions = unique_labels.size

        for sparse in (ground_truth, ground_truth + 10 ** 12, ground_truth * 2 ** 52,
                       ground_truth.astype(np.uint64) + np.uint64(2 ** 63)):
            for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
                ref = hg.assess_fragmentation_horizontal_cut(tree, altitudes, compact, measure)
                res = hg.assess_fragmentation_horizontal_cut(tree, altitudes, sparse, measure)
                self.assertTrue(np.all(res.scores() == ref.scores()))
                self.assertTrue(np.all(res.num_regions() == ref.num_regions()))
                self.assertTrue(res.num_regions_ground_truth() == num_regions)

            for measure in (hg.OptimalCutMeasure.BCE, hg.OptimalCutMeasure.DHamming, hg.OptimalCutMeasure.DCovering):
                ref = hg.make_assesser_fragmentation_optimal_cut(tree, compact, measure)
                res = hg.make_assesser_fragmentation_optimal_cut(tree, sparse, measure)
                self.assertTrue(np.all(res.fragmentation_curve().scores() == ref.fragmentation_curve().scores()))
                self.assertTrue(res.fragmentation_curve().num_regions_ground_truth() == num_regions)
                self.assertTrue(np.all(res.optimal_partition() == ref.optimal_partition()))
                curve = hg.assess_fragmentation_optimal_cut(tree, sparse, measure)
                self.assertTrue(np.all(curve.scores() == ref.fragmentation_curve().scores()))

    def test_horizontal_cut_unsigned_labels_byte_order(self):
        tree = hg.Tree((11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3))
        ground_truth = np.asarray((0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2), dtype=np.int64)

        tree_rag = hg.Tree((9, 9, 9, 10, 10, 13, 12, 11, 11, 14, 13, 12, 15, 14, 15, 15))
        altitudes_rag = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 3, 1, 2, 3))
        vertex_map = np.asarray((0, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8), dtype=np.int64)

        big = np.asarray((2 ** 63, 2 ** 63 + 1, 2 ** 64 - 1), dtype=np.uint64)
        for dtype in ('<u8', '>u8', '<u4', '>u4'):
            for values in (big, np.asarray((3, 17, 2 ** 32 - 1), dtype=np.uint64)):
                if np.dtype(dtype).itemsize == 4 and values.max() > np.iinfo(np.uint32).max:
                    continue
                labels = values[ground_truth].astype(dtype)
                for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
                    ref = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, measure)
                    res = hg.assess_fragmentation_horizontal_cut(tree, altitudes, labels, measure)
                    self.assertTrue(np.all(res.scores() == ref.scores()))
                    self.assertTrue(np.all(res.num_regions() == ref.num_regions()))

                    ref = hg.assess_fragmentation_horizontal_cut(tree_rag, altitudes_rag, ground_truth, measure,
                                                                 vertex_map=vertex_map)
                    res = hg.assess_fragmentation_horizontal_cut(tree_rag, altitudes_rag, labels, measure,
                                                                 vertex_map=vertex_map)
                    self.assertTrue(np.all(res.scores() == ref.scores()))
                    self.assertTrue(np.all(res.num_regions() == ref.num_regions()))

    def test_fragmentation_curves_label_types(self):
        tree = hg.Tree((8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 3, 4, 5), dtype=np.float64)
        ground_truth = np.asarray((0, 0, 3, 3, 3, 1, 1, 1), dtype=np.int64)
        bool_ground_truth = ground_truth == 3

        def inputs(labels):
            for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
                          np.float32, np.float64):
                yield labels.astype(dtype)
            yield labels.tolist()

        for labels in (ground_truth, bool_ground_truth):
            reference = labels.astype(np.int64)
            for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
                ref = hg.assess_fragmentation_horizontal_cut(tree, altitudes, reference, measure)
                for other in list(inputs(labels)) + [labels]:
                    res = hg.assess_fragmentation_horizontal_cut(tree, altitudes, other, measure)
                    self.assertTrue(np.all(res.scores() == ref.scores()))
                    self.assertTrue(np.all(res.num_regions() == ref.num_regions()))
                    self.assertTrue(res.num_regions_ground_truth() == ref.num_regions_ground_truth())

            for measure in (hg.OptimalCutMeasure.BCE, hg.OptimalCutMeasure.DHamming, hg.OptimalCutMeasure.DCovering):
                ref = hg.make_assesser_fragmentation_optimal_cut(tree, reference, measure)
                for other in list(inputs(labels)) + [labels]:
                    res = hg.make_assesser_fragmentation_optimal_cut(tree, other, measure)
                    self.assertTrue(np.all(res.fragmentation_curve().scores() == ref.fragmentation_curve().scores()))
                    self.assertTrue(np.all(res.optimal_partition() == ref.optimal_partition()))
                    curve = hg.assess_fragmentation_optimal_cut(tree, other, measure)
                    self.assertTrue(np.all(curve.scores() == ref.fragmentation_curve().scores()))
                    res = hg.AssesserFragmentationOptimalCut(tree, other, measure)
                    self.assertTrue(np.all(res.fragmentation_curve().scores() == ref.fragmentation_curve().scores()))
                    res = hg.AssesserFragmentationOptimalCut(tree, ground_truth=other, optimal_cut_measure=measure)
                    self.assertTrue(np.all(res.fragmentation_curve().scores() == ref.fragmentation_curve().scores()))

    def test_horizontal_cut_one_label_per_vertex(self):
        shape = (512, 512)
        g = hg.get_4_adjacency_graph(shape)
        edge_weights = np.random.default_rng(1).random(g.num_edges())
        tree, altitudes = hg.bpt_canonical(g, edge_weights)
        num_vertices = shape[0] * shape[1]
        ground_truth = np.arange(num_vertices, dtype=np.int64)

        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            curve = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, measure)
            num_regions = curve.num_regions()
            scores = curve.scores()
            self.assertTrue(curve.num_regions_ground_truth() == num_vertices)
            self.assertTrue(num_regions.size > 0)
            self.assertTrue(np.all(np.isfinite(scores)))
            self.assertTrue(np.all((scores >= 0) & (scores <= 1)))
            # with one ground-truth region per vertex, every measure equals num_regions / num_vertices
            if measure == hg.PartitionMeasure.DHamming:
                self.assertTrue(np.all(scores == num_regions / num_vertices))
            else:
                self.assertTrue(np.allclose(scores, num_regions / num_vertices, rtol=1e-9, atol=0))

    def test_optimal_cut_one_label_per_vertex(self):
        shape = (128, 128)
        g = hg.get_4_adjacency_graph(shape)
        edge_weights = np.random.default_rng(1).random(g.num_edges())
        tree, _ = hg.bpt_canonical(g, edge_weights)
        num_vertices = shape[0] * shape[1]
        ground_truth = np.arange(num_vertices, dtype=np.int64)
        max_regions = 50

        for measure in (hg.OptimalCutMeasure.BCE, hg.OptimalCutMeasure.DHamming, hg.OptimalCutMeasure.DCovering):
            curve = hg.assess_fragmentation_optimal_cut(tree, ground_truth, measure, max_regions=max_regions)
            num_regions = curve.num_regions()
            scores = curve.scores()
            self.assertTrue(curve.num_regions_ground_truth() == num_vertices)
            self.assertTrue(np.all(num_regions == np.arange(1, max_regions + 1)))
            # with one ground-truth region per vertex, every node has a score of 1 for every measure
            if measure == hg.OptimalCutMeasure.DHamming:
                self.assertTrue(np.all(scores == num_regions / num_vertices))
            else:
                self.assertTrue(np.allclose(scores, num_regions / num_vertices, rtol=1e-9, atol=0))

    def test_optimal_cut_region_without_vertex(self):
        # tree on 4 regions; no vertex is mapped to the region 2
        tree = hg.Tree((4, 4, 5, 5, 6, 6, 6))
        vertex_map = np.asarray((0, 0, 1, 3, 3), dtype=np.int64)
        ground_truth = np.asarray((0, 0, 1, 1, 1), dtype=np.int64)
        expected = {hg.OptimalCutMeasure.BCE: (13 / 5, 3, 11 / 3, 11 / 3),
                    hg.OptimalCutMeasure.DHamming: (3, 4, 5, 5),
                    hg.OptimalCutMeasure.DCovering: (3, 10 / 3, 11 / 3, 11 / 3)}
        for measure, scores in expected.items():
            assesser = hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, measure, vertex_map=vertex_map)
            curve = assesser.fragmentation_curve()
            self.assertTrue(np.all(curve.num_regions() == (1, 2, 3, 4)))
            self.assertTrue(np.all(np.isfinite(curve.scores())))
            self.assertTrue(np.allclose(curve.scores(), np.asarray(scores) / 4))
            self.assertTrue(assesser.optimal_number_of_regions() == 3)
            self.assertTrue(np.isfinite(assesser.optimal_score()))
            # optimal cut: leaves 0 and 1, and node 5
            self.assertTrue(np.all(assesser.optimal_partition() == (0, 1, 5, 5)))

    def test_fragmentation_curves_subtree_without_vertex(self):
        # perfect binary tree on 8 regions; no vertex is mapped to the regions 4 to 7 (nodes 10, 11 and 13)
        tree = hg.Tree((8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 14))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7), dtype=np.float64)
        vertex_map = np.asarray((0, 0, 1, 2, 3, 3), dtype=np.int64)
        ground_truth = np.asarray((0, 0, 1, 1, 2, 2), dtype=np.int64)
        for measure in (hg.OptimalCutMeasure.BCE, hg.OptimalCutMeasure.DHamming, hg.OptimalCutMeasure.DCovering):
            assesser = hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, measure, vertex_map=vertex_map)
            curve = assesser.fragmentation_curve()
            self.assertTrue(np.all(np.isfinite(curve.scores())))
            self.assertTrue(np.all(curve.num_regions() == np.arange(1, 9)))
            self.assertTrue(np.isfinite(assesser.optimal_score()))
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            curve = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, measure,
                                                           vertex_map=vertex_map)
            self.assertTrue(np.all(np.isfinite(curve.scores())))

    def test_fragmentation_curves_vertex_map_values(self):
        g = hg.get_4_adjacency_graph((2, 4))
        rag = hg.make_region_adjacency_graph_from_labelisation(g, np.asarray((0, 0, 1, 1, 2, 2, 3, 3)))
        tree, altitudes = hg.bpt_canonical(rag, np.arange(rag.num_edges(), dtype=np.float64) + 1)
        ground_truth = np.asarray((0, 0, 0, 1, 1, 1, 1, 2), dtype=np.int64)
        vertex_map = np.asarray(hg.CptRegionAdjacencyGraph.get_vertex_map(rag), dtype=np.int64)

        # explicit valid vertex map: same results as the vertex map deduced from the rag
        ref = hg.assess_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
        res = hg.assess_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE, vertex_map=vertex_map)
        self.assertTrue(np.all(res.scores() == ref.scores()))
        ref = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, hg.PartitionMeasure.BCE)
        res = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, hg.PartitionMeasure.BCE,
                                                     vertex_map=vertex_map)
        self.assertTrue(np.all(res.scores() == ref.scores()))

        for value in (4, 7, 1000, -1):
            invalid = vertex_map.copy()
            invalid[7] = value
            with self.assertRaisesRegex(RuntimeError, "Vertex map values must be leaves of the tree"):
                hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE,
                                                           vertex_map=invalid)
            with self.assertRaisesRegex(RuntimeError, "Vertex map values must be leaves of the tree"):
                hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, hg.PartitionMeasure.BCE,
                                                       vertex_map=invalid)

    def test_fragmentation_curves_empty_inputs(self):
        tree = hg.Tree(np.empty(0, dtype=np.int64))
        altitudes = np.empty(0, dtype=np.float64)
        ground_truth = np.empty(0, dtype=np.int64)
        with self.assertRaises(RuntimeError):
            hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
        with self.assertRaises(RuntimeError):
            hg.assess_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
        with self.assertRaises(RuntimeError):
            hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, hg.PartitionMeasure.BCE)

    def test_fragmentation_curves_negative_labels(self):
        tree = hg.Tree((8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 3, 4, 5), dtype=np.float64)
        ground_truth = np.asarray((0, 0, 1, 1, 1, -1, 2, 2), dtype=np.int32)
        with self.assertRaises(RuntimeError):
            hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, hg.PartitionMeasure.BCE)
        with self.assertRaises(RuntimeError):
            hg.assess_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
        with self.assertRaises(RuntimeError):
            hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
        with self.assertRaises(RuntimeError):
            hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth.tolist(), hg.PartitionMeasure.BCE)
        with self.assertRaises(RuntimeError):
            hg.make_assesser_fragmentation_optimal_cut(tree, ground_truth.tolist(), hg.OptimalCutMeasure.BCE)

    def test_fragmentation_curves_float_labels(self):
        tree = hg.Tree((8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14))
        altitudes = np.asarray((0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 3, 4, 5), dtype=np.float64)
        # labels 0 and 256 are distinct (they were merged by a conversion to 8 bits)
        ground_truth = np.asarray((0, 0, 256, 256, 128, 1, 1, 1), dtype=np.int64)
        for dtype in (np.float32, np.float64):
            labels = ground_truth.astype(dtype)
            ref = hg.assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, hg.PartitionMeasure.BCE)
            res = hg.assess_fragmentation_horizontal_cut(tree, altitudes, labels, hg.PartitionMeasure.BCE)
            self.assertTrue(np.all(res.scores() == ref.scores()))
            self.assertTrue(res.num_regions_ground_truth() == 4)
            ref = hg.assess_fragmentation_optimal_cut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
            res = hg.assess_fragmentation_optimal_cut(tree, labels, hg.OptimalCutMeasure.BCE)
            self.assertTrue(np.all(res.scores() == ref.scores()))
            self.assertTrue(res.num_regions_ground_truth() == 4)

        for bad in (0.5, np.nan, np.inf):
            labels = ground_truth.astype(np.float64)
            labels[2] = bad
            with self.assertRaisesRegex(ValueError, "ground_truth"):
                hg.assess_fragmentation_horizontal_cut(tree, altitudes, labels, hg.PartitionMeasure.BCE)
            with self.assertRaisesRegex(ValueError, "ground_truth"):
                hg.make_assesser_fragmentation_optimal_cut(tree, labels, hg.OptimalCutMeasure.BCE)
            with self.assertRaisesRegex(ValueError, "ground_truth"):
                hg.assess_fragmentation_optimal_cut(tree, labels, hg.OptimalCutMeasure.BCE)
        for bad in (0.5, np.nan, np.inf, 2.0 ** 63):
            labels = ground_truth.astype(np.float64)
            labels[2] = bad
            with self.assertRaisesRegex(ValueError, "ground_truth"):
                hg.AssesserFragmentationOptimalCut(tree, labels, hg.OptimalCutMeasure.BCE)
        labels = ground_truth.astype(np.complex128)
        with self.assertRaisesRegex(TypeError, "ground_truth"):
            hg.assess_fragmentation_horizontal_cut(tree, altitudes, labels, hg.PartitionMeasure.BCE)
        with self.assertRaisesRegex(TypeError, "ground_truth"):
            hg.make_assesser_fragmentation_optimal_cut(tree, labels, hg.OptimalCutMeasure.BCE)
        with self.assertRaisesRegex(TypeError, "ground_truth"):
            hg.AssesserFragmentationOptimalCut(tree, labels, hg.OptimalCutMeasure.BCE)

        # uint64 labels larger than the largest int64 value
        labels = ground_truth.astype(np.uint64) + np.uint64(2 ** 63)
        ref = hg.AssesserFragmentationOptimalCut(tree, ground_truth, hg.OptimalCutMeasure.BCE)
        res = hg.AssesserFragmentationOptimalCut(tree, labels, hg.OptimalCutMeasure.BCE)
        self.assertTrue(np.all(res.fragmentation_curve().scores() == ref.fragmentation_curve().scores()))


if __name__ == '__main__':
    unittest.main()
