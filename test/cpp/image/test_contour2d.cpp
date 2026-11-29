/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Contributor(s) : Benjamin Perret                                         *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

#include "../test_utils.hpp"
#include "higra/image/contour_2d.hpp"

namespace test_contour_2d {

    using namespace hg;
    using namespace std;

    auto contour_2_khalimsky(const hg::ugraph &graph, const std::array<index_t, 2> &shape, const contour_2d &contour) {
        std::array<index_t, 2> res_shape{shape[0] * 2 - 1, shape[1] * 2 - 1};
        array_2d<index_t> result = hg::zeros<index_t>({res_shape[0], res_shape[1]});
        embedding_grid_2d embedding(shape);
        index_t count = 0;

        auto edge_to_k = [&graph, &embedding](index_t edge_index) {
            auto &e = edge_from_index(edge_index, graph);
            auto s = source(e, graph);
            auto t = target(e, graph);

            auto ti = embedding.lin2grid(t);
            auto si = embedding.lin2grid(s);
            return ti + si;
        };

        for (const auto &polyline: contour) {

            for (const auto &segment: polyline) {
                count++;
                for (const auto &e: segment) {
                    auto k = edge_to_k(e.first);
                    result(k[0], k[1]) = count;
                }
                auto kf = edge_to_k(segment.first().first);
                result(kf[0], kf[1]) = invalid_index * count;
                auto kl = edge_to_k(segment.last().first);
                result(kl[0], kl[1]) = invalid_index * count;
            }
        }
        /*
        if(interp){
            embedding_grid_2d res_embedding(res_shape);
            auto adj4 = get_4_adjacency_implicit_graph(res_embedding);
            auto flat_res = result.flat();

            for (long y = 1; y < shape[0] * 2 - 2; y += 2) {
                for (long x = 1; x < shape[1] * 2 - 2; x += 2) {
                    auto v = res_embedding.grid2lin({y, x});
                    index_t max_v = std::numeric_limits<index_t>::lowest();
                    for (auto av: adjacent_vertex_iterator(v, adj4)) {
                        max_v = std::max(max_v, flat_res(av));
                    }
                    result(y, x) = max_v;
                }
            }
        }
        */
        return result;
    }

    TEST_CASE("contour 2d empty", "[contour_2d]") {

        auto g = get_4_adjacency_graph({4, 5});

        hg::array<int> data{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0
        };

        auto r = fit_contour_2d(g, {4, 5}, data);

        REQUIRE(r.size() == 0);
    }

    TEST_CASE("contour 2d simple", "[contour_2d]") {

        std::array<index_t, 2> shape{4, 5};
        auto g = get_4_adjacency_graph(shape);

        hg::array<int> data{
                0, 0, 1, 0, 2, 0, 3, 0, 0, 0, 0, 1, 0, 2, 0, 3, 0, 0, 0, 1, 1, 1, 2, 0, 3, 0, 0, 0, 0, 2,
                3
        };


        hg::array<int> ref{
                {0, 0, 0, 9, 0, 7, 0, 8, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 1, 0, 2, 0, 3, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 1, 0, 2, 0, 3, 0},
                {9, 0, 1, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 7, 0, 8, 0}
        };

        auto contours = fit_contour_2d(g, shape, data);
        auto contours_khalimsky = contour_2_khalimsky(g, shape, contours);

        REQUIRE(is_in_bijection(ref, contours_khalimsky));
    }

    TEST_CASE("contour 2d no intersection", "[contour_2d]") {

        std::array<index_t, 2> shape{5, 5};
        auto g = get_4_adjacency_graph(shape);

        array_1d<index_t> data({40}, 0);
        data(14) = 1;
        data(20) = 1;
        data(22) = 1;
        data(23) = 1;

        array_2d<index_t> ref{
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 1, 0, 0, 0, 0},
                {0, 0, 0, 1, 0, 2, 0, 0, 0},
                {0, 0, 0, 0, 2, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0}
        };

        auto contours = fit_contour_2d(g, shape, data);
        auto contours_khalimsky = contour_2_khalimsky(g, shape, contours);

        REQUIRE(is_in_bijection(ref, contours_khalimsky));
    }

    TEST_CASE("contour 2d more complex", "[contour_2d]") {

        std::array<index_t, 2> shape{4, 5};
        auto g = get_4_adjacency_graph(shape);

        hg::array<int> data{
                0, 0, 1, 0, 2, 0, 3, 0, 0, 0, 0, 1, 0, 2, 4, 3, 0, 0, 0, 1, 1, 1, 2, 0, 3, 0, 0, 0, 1, 2,
                3
        };

        hg::array<int> ref{
                {0, 0, 0, 1, 0, 6, 0, 8, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 1, 0, 6, 0, 9, 0},
                {0, 0, 0, 0, 5, 0, 0, 0, 0},
                {0, 0, 0, 2, 0, 7, 0, 9, 0},
                {3, 0, 3, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 4, 0, 7, 0, 8, 0}
        };

        auto contours = fit_contour_2d(g, shape, data);
        auto contours_khalimsky = contour_2_khalimsky(g, shape, contours);

        REQUIRE(is_in_bijection(ref, contours_khalimsky));
    }

    TEST_CASE("contour 2d subdivide nothing", "[contour_2d]") {

        std::array<index_t, 2> shape{4, 5};
        auto g = get_4_adjacency_graph(shape);

        hg::array<int> data{
                0, 0, 1, 0, 2, 0, 3, 0, 0, 0, 0, 1, 0, 2, 4, 3, 0, 0, 0, 1, 1, 1, 2, 0, 3, 0, 0, 0, 1, 2,
                3
        };


        hg::array<int> ref{
                {0, 0, 0, 1, 0, 6, 0, 8, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 1, 0, 6, 0, 9, 0},
                {0, 0, 0, 0, 5, 0, 0, 0, 0},
                {0, 0, 0, 2, 0, 7, 0, 9, 0},
                {3, 0, 3, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 4, 0, 7, 0, 8, 0}
        };

        auto contours = fit_contour_2d(g, shape, data);
        contours.subdivide();
        auto contours_khalimsky = contour_2_khalimsky(g, shape, contours);

        REQUIRE(is_in_bijection(ref, contours_khalimsky));
    }

    TEST_CASE("contour 2d subdivide simple", "[contour_2d]") {

        std::array<index_t, 2> shape{4, 5};
        auto g = get_4_adjacency_graph(shape);

        hg::array<int> data{
                0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                0
        };

        hg::array<int> ref{
                {0, 0, 0, 2, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 1, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 3, 0, 0, 0, 0, 0},
                {4, 0, 4, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0}
        };

        auto contours = fit_contour_2d(g, shape, data);
        contours.subdivide(0.000001, false, 0);
        auto contours_khalimsky = contour_2_khalimsky(g, shape, contours);

        REQUIRE(is_in_bijection(ref, contours_khalimsky));
    }

    TEST_CASE("contour 2d indexing returns stored polylines", "[contour_2d]") {

        std::array<index_t, 2> shape{4, 5};
        auto g = get_4_adjacency_graph(shape);

        hg::array<int> data{
                0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                0
        };

        auto contours = fit_contour_2d(g, shape, data);
        const auto &const_contours = contours;
        REQUIRE(contours.size() > 0);
        REQUIRE(&contours[0] == &*contours.begin());
        REQUIRE(&const_contours[0] == &*const_contours.begin());

        contours[0].subdivide(0.000001, false, 0);
        REQUIRE(contours[0].size() > 1);
    }

    TEST_CASE("contour 2d subdivide simple 2", "[contour_2d]") {

        std::array<index_t, 2> shape{4, 5};
        auto g = get_4_adjacency_graph(shape);

        hg::array<int> data{
                0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0
        };

        hg::array<int> ref{
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {1, 0, 0, 0, 5, 0, 0, 0, 7},
                {0, 2, 0, 4, 0, 6, 0, 8, 0},
                {0, 0, 3, 0, 0, 0, 7, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0},
                {0, 0, 0, 0, 0, 0, 0, 0, 0}
        };

        auto contours = fit_contour_2d(g, shape, data);
        contours.subdivide(0.000001, false, 0);
        auto contours_khalimsky = contour_2_khalimsky(g, shape, contours);

        REQUIRE(is_in_bijection(ref, contours_khalimsky));
    }

    TEST_CASE("test rag_2d_vertex_perimeter_and_edge_length simple", "[contour_2d]") {

        std::array<index_t, 2> shape{3, 2};
        auto g = get_4_adjacency_graph(shape);

        hg::array<int> vertex_labels{
                1, 2,
                3, 3,
                4, 4
        };

        auto rag = make_region_adjacency_graph_from_labelisation(g, vertex_labels);

        auto res = rag_2d_vertex_perimeter_and_edge_length(rag, shape, g);
        auto &vertex_perimeter = res.first;
        auto &edge_length = res.second;

        array_1d<double> ref_perimeter{4, 4, 6, 6};
        array_1d<double> ref_length{1, 1, 1, 2};

        REQUIRE((vertex_perimeter == ref_perimeter));
        REQUIRE((edge_length == ref_length));
    }
}