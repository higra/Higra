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

    def test_assess_partition(self):
        candidate = np.asarray((0, 0, 0, 1, 1, 1, 2, 2, 2), dtype=np.int32)
        gt1 = np.asarray((0, 0, 1, 1, 1, 2, 2, 3, 3), dtype=np.int32)
        gt2 = np.asarray((0, 0, 0, 0, 1, 1, 1, 1, 1), dtype=np.int32)

        dh1 = hg.assess_partition(candidate, gt1, hg.PartitionMeasure.DHamming)
        s1 = 6.0 / 9
        self.assertTrue(s1 == dh1)

        dh2 = hg.assess_partition(candidate, gt2, hg.PartitionMeasure.DHamming)
        s2 = 8.0 / 9
        self.assertTrue(s2 == dh2)

        dh = hg.assess_partition(candidate, np.stack((gt1, gt2)), hg.PartitionMeasure.DHamming)
        self.assertTrue(np.isclose((s1 + s2) / 2.0, dh))

    def test_assess_partition_measures_non_contiguous_labels(self):
        candidate = np.asarray((0, 0, 1, 1, 1, 2, 2, 0, 2, 1, 1, 2), dtype=np.int32)
        # labels 0 and 2 are not used
        gt1 = np.asarray((1, 1, 1, 3, 3, 3, 3, 4, 4, 4, 1, 1), dtype=np.int32)
        gt2 = np.asarray((0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2), dtype=np.int32)

        expected = {hg.PartitionMeasure.BCE: (0.3652777777777778, 0.4666666666666666, 0.4159722222222222),
                    hg.PartitionMeasure.DHamming: (0.5, 0.75, 0.625),
                    hg.PartitionMeasure.DCovering: (0.3134920634920635, 0.4523809523809524, 0.3829365079365079)}

        for measure, (ref1, ref2, ref12) in expected.items():
            for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64):
                c = candidate.astype(dtype)
                self.assertTrue(np.isclose(hg.assess_partition(c, gt1.astype(dtype), measure), ref1, rtol=1e-14))
                self.assertTrue(np.isclose(hg.assess_partition(c, gt2.astype(dtype), measure), ref2, rtol=1e-14))
                self.assertTrue(np.isclose(hg.assess_partition(c, np.stack((gt1, gt2)).astype(dtype), measure),
                                           ref12, rtol=1e-14))
            # 2d labelisations and a stack of 2d ground truths
            self.assertTrue(np.isclose(hg.assess_partition(candidate.reshape(3, 4),
                                                           np.stack((gt1, gt2)).reshape(2, 3, 4), measure),
                                       ref12, rtol=1e-14))
            # candidate with unused labels
            sparse_candidate = np.asarray((0, 0, 2, 2, 2, 5, 5, 0, 5, 2, 2, 5), dtype=np.int32)
            self.assertTrue(np.isclose(hg.assess_partition(sparse_candidate, gt2, measure), ref2, rtol=1e-14))


    def test_assess_partition_non_contiguous_labels(self):
        candidate = np.asarray((0, 0, 2, 2), dtype=np.int32)
        ground_truth = np.asarray((0, 0, 1, 1), dtype=np.int32)
        ground_truths = np.asarray(((0, 0, 1, 1), (0, 0, 3, 3)), dtype=np.int32)
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            self.assertTrue(hg.assess_partition(candidate, ground_truth, measure) == 1)
            self.assertTrue(hg.assess_partition(ground_truth, candidate, measure) == 1)
            self.assertTrue(hg.assess_partition(candidate, ground_truths, measure) == 1)

    def test_assess_partition_large_labels(self):
        candidate = np.asarray((0, 0, 1, 1, 1, 2, 2, 0, 2, 1, 1, 2), dtype=np.int64)
        gt1 = np.asarray((1, 1, 1, 3, 3, 3, 3, 0, 0, 0, 1, 1), dtype=np.int64)
        gt2 = np.asarray((0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2), dtype=np.int64)
        ground_truths = np.stack((gt1, gt2))
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            ref = hg.assess_partition(candidate, ground_truths, measure)
            # same partitions with labels shifted by a large value
            self.assertTrue(hg.assess_partition(candidate + 10 ** 12, ground_truths, measure) == ref)
            self.assertTrue(hg.assess_partition(candidate, ground_truths + 10 ** 12, measure) == ref)
            self.assertTrue(hg.assess_partition(candidate * 10 ** 15, ground_truths * 2 ** 61, measure) == ref)
            self.assertTrue(hg.assess_partition((candidate * 10 ** 15).astype(np.uint64),
                                                ground_truths.astype(np.uint64) + np.uint64(2 ** 63), measure) == ref)

    def test_assess_partition_label_types(self):
        candidate = np.asarray((0, 0, 1, 1, 1, 2, 2, 0, 2, 1, 1, 2), dtype=np.int64)
        gt1 = np.asarray((1, 1, 1, 3, 3, 3, 3, 0, 0, 0, 1, 1), dtype=np.int64)
        gt2 = np.asarray((0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2), dtype=np.int64)
        ground_truths = np.stack((gt1, gt2))
        big = np.uint64(2 ** 63)
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            ref = hg.assess_partition(candidate, gt1, measure)
            ref_stack = hg.assess_partition(candidate, ground_truths, measure)
            for dtype in (np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64,
                          np.float32, np.float64):
                self.assertTrue(hg.assess_partition(candidate.astype(dtype), gt1.astype(dtype), measure) == ref)
                self.assertTrue(hg.assess_partition(candidate, gt1.astype(dtype), measure) == ref)
                self.assertTrue(hg.assess_partition(candidate.astype(dtype), ground_truths, measure) == ref_stack)
                self.assertTrue(hg.assess_partition(candidate.astype(dtype), ground_truths.astype(dtype),
                                                    measure) == ref_stack)
            # python lists
            self.assertTrue(hg.assess_partition(candidate.tolist(), gt1.tolist(), measure) == ref)
            self.assertTrue(hg.assess_partition(candidate.tolist(), ground_truths.tolist(), measure) == ref_stack)
            # unsigned labels above the int64 range, alone or mixed with small labels
            straddling = np.where(gt1 % 2 == 0, gt1.astype(np.uint64), gt1.astype(np.uint64) + big)
            self.assertTrue(hg.assess_partition(candidate.astype(np.uint64) + big, straddling, measure) == ref)
            self.assertTrue(hg.assess_partition(candidate, ground_truths.astype(np.uint64) + big,
                                                measure) == ref_stack)
            # keyword argument
            self.assertTrue(hg.assess_partition(candidate, gt1, partition_measure=measure) == ref)

        # booleans are labels 0 and 1
        bool_candidate = candidate % 2 == 0
        bool_gt = gt1 > 1
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            ref = hg.assess_partition(bool_candidate.astype(np.int64), bool_gt.astype(np.int64), measure)
            self.assertTrue(hg.assess_partition(bool_candidate, bool_gt, measure) == ref)
            self.assertTrue(hg.assess_partition(bool_candidate.tolist(), bool_gt.tolist(), measure) == ref)

    def test_assess_partition_negative_labels(self):
        labels = np.asarray((0, 0, 1, 1), dtype=np.int32)
        negative = np.asarray((0, 0, -1, 1), dtype=np.int32)
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            with self.assertRaises(RuntimeError):
                hg.assess_partition(negative, labels, measure)
            with self.assertRaises(RuntimeError):
                hg.assess_partition(labels, negative, measure)
            with self.assertRaises(RuntimeError):
                hg.assess_partition(labels, np.stack((labels, negative)), measure)
            with self.assertRaises(RuntimeError):
                hg.assess_partition(negative.tolist(), labels.tolist(), measure)

    def test_assess_partition_empty(self):
        empty = np.zeros((0,), dtype=np.int32)
        candidate = np.asarray((0, 1), dtype=np.int64)
        no_ground_truth = np.empty((0, 2), dtype=np.int64)
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            with self.assertRaises(RuntimeError):
                hg.assess_partition(empty, empty, measure)
            with self.assertRaises(RuntimeError):
                hg.assess_partition(candidate, no_ground_truth, measure)

    def test_assess_partition_float_labels(self):
        candidate = np.asarray((0, 0, 1, 1, 2, 2), dtype=np.int64)
        ground_truth = np.asarray((0, 0, 0, 1, 1, 1), dtype=np.int64)
        for measure in (hg.PartitionMeasure.BCE, hg.PartitionMeasure.DHamming, hg.PartitionMeasure.DCovering):
            # floating-point labels with integer values: same result as int64 labels, including values that do not
            # fit in 8 bits
            for values in ((0, 128, 1, 1, 2, 2), (0, 257, 1, 1, 2, 2), (0, 2 ** 40, 1, 1, 2, 2)):
                ref = hg.assess_partition(np.asarray(values, dtype=np.int64), ground_truth, measure)
                for dtype in (np.float32, np.float64, np.longdouble):
                    self.assertTrue(hg.assess_partition(np.asarray(values, dtype=dtype), ground_truth, measure) == ref)
                    self.assertTrue(hg.assess_partition(ground_truth, np.asarray(values, dtype=dtype), measure) ==
                                    hg.assess_partition(ground_truth, np.asarray(values, dtype=np.int64), measure))
            self.assertTrue(hg.assess_partition(candidate.astype(np.float16), ground_truth, measure) ==
                            hg.assess_partition(candidate, ground_truth, measure))

            for bad in (0.5, np.nan, np.inf, -np.inf, 2.0 ** 63):
                labels = candidate.astype(np.float64)
                labels[1] = bad
                with self.assertRaisesRegex(ValueError, "candidate"):
                    hg.assess_partition(labels, ground_truth, measure)
                with self.assertRaisesRegex(ValueError, "ground_truth"):
                    hg.assess_partition(ground_truth, labels, measure)
            for dtype in (np.complex64, np.complex128):
                with self.assertRaisesRegex(TypeError, "candidate"):
                    hg.assess_partition(candidate.astype(dtype), ground_truth, measure)
                with self.assertRaisesRegex(TypeError, "ground_truth"):
                    hg.assess_partition(candidate, ground_truth.astype(dtype), measure)


if __name__ == '__main__':
    unittest.main()
