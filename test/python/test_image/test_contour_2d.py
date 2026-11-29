############################################################################
# Copyright ESIEE Paris (2018)                                             #
#                                                                          #
# Contributor(s) : Benjamin Perret                                         #
#                                                                          #
# Distributed under the terms of the CECILL-B License.                     #
#                                                                          #
# The full license is in the file LICENSE, distributed with this software. #
############################################################################

import gc
import sys
import unittest
import higra as hg
import numpy as np


class TestContour2d(unittest.TestCase):

    @staticmethod
    def contour_2_khalimsky(graph, shape, contour):
        res_shape = (shape[0] * 2 - 1, shape[1] * 2 - 1)
        result = np.zeros(res_shape, np.int64)

        embedding = hg.EmbeddingGrid2d(shape)
        count = 0

        def edge_to_k(edge_index):
            e = graph.edge_from_index(edge_index)
            s = e[0]
            t = e[1]

            ti = embedding.lin2grid(t)
            si = embedding.lin2grid(s)
            return ti + si

        for polyline in contour:
            for segment in polyline:
                count += 1
                for e in segment:
                    p = edge_to_k(e[0])
                    result[p[0], p[1]] = count

                p = edge_to_k(segment[0][0])
                result[p[0], p[1]] = -1 * count
                p = edge_to_k(segment[len(segment) - 1][0])
                result[p[0], p[1]] = -1 * count

        return result

    def test_fit_contour_2d(self):
        shape = (4, 5)
        g = hg.get_4_adjacency_graph(shape)

        data = np.asarray((0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0), np.int32)

        ref = np.asarray(((0, 0, 0, 0, 0, 0, 0, 0, 0),
                          (1, 0, 0, 0, 5, 0, 0, 0, 7),
                          (0, 2, 0, 4, 0, 6, 0, 8, 0),
                          (0, 0, 3, 0, 0, 0, 7, 0, 0),
                          (0, 0, 0, 0, 0, 0, 0, 0, 0),
                          (0, 0, 0, 0, 0, 0, 0, 0, 0),
                          (0, 0, 0, 0, 0, 0, 0, 0, 0)), np.int32)

        contours = hg.fit_contour_2d(g, shape, data)
        contours.subdivide(0.000001, False, 0)
        contours_khalimsky = TestContour2d.contour_2_khalimsky(g, shape, contours)
        self.assertTrue(hg.is_in_bijection(ref, contours_khalimsky))

    def test_contour_segment_distance_to_point(self):
        g = hg.get_4_adjacency_graph((4, 5))
        data = np.asarray((1, 0, 2, 1, 1, 1, 2, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 2, 0, 0, 0, 2, 0, 0, 0, 1, 0,
                           0), dtype=np.float64)
        contours = hg.fit_contour_2d(g, (4, 5), data)
        polyline = contours[0]
        segment = polyline[0]

        self.assertAlmostEqual(segment.distance_to_point(np.array([3., 0.])), 3.0413812651491097)
        self.assertAlmostEqual(segment.distance_to_point([0., 3.]), 2.5)
        self.assertAlmostEqual(segment.distance_to_point((0., 3.)), 2.5)
        self.assertAlmostEqual(segment.distance_to_point(np.array([3, 0], dtype=np.int64)), 3.0413812651491097)
        self.assertAlmostEqual(segment.distance_to_point(np.array([3., 9., 0.])[::2]), 3.0413812651491097)

        for point in ([1., 2., 3.], [1.], np.array([[3.], [0.]]), np.array([[3., 0.]]), np.float64(3.), None):
            with self.assertRaises(TypeError):
                segment.distance_to_point(point)

    def test_rag_2d_vertex_perimeter_and_edge_length_simple(self):

        shape = (3, 2)
        g = hg.get_4_adjacency_graph(shape)

        vertex_labels = np.array((1, 2,
                                  3, 3,
                                  4, 4))

        rag = hg.make_region_adjacency_graph_from_labelisation(g, vertex_labels)
        vertex_perimeter, edge_length = hg.rag_2d_vertex_perimeter_and_edge_length(rag)

        ref_perimeter = (4, 4, 6, 6)
        ref_length = (1, 1, 1, 2)

        self.assertTrue(np.all(vertex_perimeter == ref_perimeter))
        self.assertTrue(np.all(edge_length == ref_length))

    @staticmethod
    def get_contour():
        g = hg.get_4_adjacency_graph((4, 5))
        data = np.asarray((0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0), np.int32)
        contour = hg.fit_contour_2d(g, (4, 5), data)
        contour.subdivide(0.000001, False, 0)
        return contour

    @staticmethod
    def contour_values(contour):
        return [[list(segment) for segment in polyline] for polyline in contour]

    def test_contour_getitem_returns_stored_polyline(self):
        contour = TestContour2d.get_contour()
        polyline = contour[0]
        self.assertEqual(len(polyline), 4)
        polyline.subdivide(1000, False, 0)
        self.assertEqual(len(polyline), 1)
        self.assertEqual(len(contour[0]), 1)

        contour = TestContour2d.get_contour()
        contour[0].subdivide(1000, False, 0)
        self.assertEqual(len(contour[0]), 1)

    def test_contour_getitem_bounds(self):
        contour = TestContour2d.get_contour()
        values = TestContour2d.contour_values(contour)
        polyline = contour[0]
        segment = polyline[1]

        for sequence, n in ((contour, 1), (polyline, 4), (segment, 3)):
            self.assertEqual(len(sequence), n)
            for i in (n, n + 1, -n - 1, -n - 2):
                with self.assertRaises(IndexError):
                    sequence[i]

        self.assertEqual(TestContour2d.contour_values([contour[-1]]), values)
        self.assertEqual(list(polyline[-1]), values[0][-1])
        self.assertEqual(list(polyline[-4]), values[0][0])
        self.assertEqual(segment[-1], values[0][1][-1])
        self.assertEqual(segment[-3], values[0][1][0])

    def test_contour_references_keep_owner_alive(self):
        contour = TestContour2d.get_contour()
        values = TestContour2d.contour_values(contour)
        base = sys.getrefcount(contour)
        polyline = contour[0]
        self.assertEqual(sys.getrefcount(contour), base + 1)
        it = iter(contour)
        self.assertEqual(sys.getrefcount(contour), base + 2)
        del it
        base_polyline = sys.getrefcount(polyline)
        segment = polyline[0]
        self.assertEqual(sys.getrefcount(polyline), base_polyline + 1)
        segments = list(polyline)
        self.assertEqual(sys.getrefcount(polyline), base_polyline + 1 + len(segments))
        base_segment = sys.getrefcount(segment)
        it = iter(segment)
        self.assertEqual(sys.getrefcount(segment), base_segment + 1)
        del it, segments, segment, polyline
        self.assertEqual(sys.getrefcount(contour), base)

        def reuse_memory():
            gc.collect()
            return [TestContour2d.get_contour() for _ in range(10)]

        it = iter(TestContour2d.get_contour())
        others = reuse_memory()
        self.assertEqual(TestContour2d.contour_values(it), values)

        polyline = TestContour2d.get_contour()[0]
        others = reuse_memory()
        self.assertEqual(TestContour2d.contour_values([polyline]), values)

        segment = TestContour2d.get_contour()[0][1]
        others = reuse_memory()
        self.assertEqual(list(segment), values[0][1])

        segments = list(TestContour2d.get_contour()[0])
        others = reuse_memory()
        self.assertEqual([list(s) for s in segments], values[0])

        it = iter(TestContour2d.get_contour()[0][1])
        others = reuse_memory()
        self.assertEqual(list(it), values[0][1])


if __name__ == '__main__':
    unittest.main()
