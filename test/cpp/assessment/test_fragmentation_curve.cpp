/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Contributor(s) : Benjamin Perret                                         *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

#include "higra/assessment/fragmentation_curve.hpp"
#include "higra/assessment/partition.hpp"
#include "higra/image/graph_image.hpp"
#include "higra/hierarchy/hierarchy_core.hpp"
#include "higra/hierarchy/watershed_hierarchy.hpp"
#include "higra/hierarchy/component_tree.hpp"
#include "higra/algo/rag.hpp"
#include "../test_utils.hpp"
#include <cstring>

namespace test_fragmentation_curve {

    using namespace hg;

    TEST_CASE("fragmentation curve BCE optimal cut", "[fragmentation_curve]") {
            tree t(array_1d<index_t>{ 8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14 });
            array_1d<char> ground_truth{ 0, 0, 1, 1, 1, 2, 2, 2 };

            assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::BCE);

            REQUIRE(assesser.optimal_number_of_regions() == 3);
            REQUIRE(almost_equal(assesser.optimal_score(), (2 + 4.0 / 3 + 2.5) / num_leaves(t)));

            auto res = assesser.fragmentation_curve();
            auto &res_scores = res.scores();
            auto &res_k = res.num_regions();
            REQUIRE(3 == res.num_regions_ground_truth());
            REQUIRE(almost_equal(res.optimal_score(), (2 + 4.0 / 3 + 2.5) / num_leaves(t)));
            REQUIRE(res.optimal_number_of_regions() == 3);

            array_1d<double> ref_scores{
                2.75, 4.5, 2 + 4.0 / 3 + 2.5, 2 + 4.0 / 3 + 2, 2 + 4.0 / 3 + 4.0 / 3,
                        2 + 4.0 / 3 + 4.0 / 3, 4, 3
            };
            array_1d<size_t> ref_k{ 1, 2, 3, 4, 5, 6, 7, 8 };

            REQUIRE(res_scores == (hg_test::divided(ref_scores, num_leaves(t))));
            REQUIRE(res_k == ref_k);
    }

    TEST_CASE("fragmentation curve BCE optimal cut non contiguous labels", "[fragmentation_curve]") {
        tree t(array_1d<index_t>{ 8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14 });
        array_1d<char> ground_truth{ 1, 1, 2, 2, 2, 5, 5, 5 };

        assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::BCE);

        REQUIRE(assesser.optimal_number_of_regions() == 3);
        REQUIRE(almost_equal(assesser.optimal_score(), (2 + 4.0 / 3 + 2.5) / num_leaves(t)));

        auto res = assesser.fragmentation_curve();
        auto &res_scores = res.scores();
        auto &res_k = res.num_regions();
        REQUIRE(3 == res.num_regions_ground_truth());
        REQUIRE(almost_equal(res.optimal_score(), (2 + 4.0 / 3 + 2.5) / num_leaves(t)));
        REQUIRE(res.optimal_number_of_regions() == 3);

        array_1d<double> ref_scores{
                2.75, 4.5, 2 + 4.0 / 3 + 2.5, 2 + 4.0 / 3 + 2, 2 + 4.0 / 3 + 4.0 / 3,
                2 + 4.0 / 3 + 4.0 / 3, 4, 3
        };
        array_1d<size_t> ref_k{ 1, 2, 3, 4, 5, 6, 7, 8 };

        REQUIRE(res_scores == (hg_test::divided(ref_scores, num_leaves(t))));
        REQUIRE(res_k == ref_k);
    }

    TEST_CASE("fragmentation curve BCE optimal cut on rag", "[fragmentation_curve]") {
         array_1d<index_t> vertex_map{ 0, 0, 1, 1, 2, 2, 3, 4 };
            tree t(array_1d<index_t>{ 6, 6, 5, 5, 7, 7, 8, 8, 8 });
            array_1d<char> ground_truth{ 0, 0, 1, 1, 1, 2, 2, 2 };

            assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::BCE, vertex_map);

            REQUIRE(assesser.optimal_number_of_regions() == 3);
            REQUIRE(almost_equal(assesser.optimal_score(), (2 + 4.0 / 3 + 2.5) / num_leaves(t)));

            auto res = assesser.fragmentation_curve();
            auto &res_scores = res.scores();
            auto &res_k = res.num_regions();
            REQUIRE(3 == res.num_regions_ground_truth());

            array_1d<double> ref_scores{ 2.75, 4.5, 2 + 4.0 / 3 + 2.5, 2 + 4.0 / 3 + 2, 2 + 4.0 / 3 + 4.0 / 3 };
            array_1d<size_t> ref_k{ 1, 2, 3, 4, 5 };

            REQUIRE(hg::allclose(res_scores, hg_test::divided(ref_scores, num_leaves(t))));
            REQUIRE(res_k == ref_k);
    }

    TEST_CASE("fragmentation curve DHaming optimal cut", "[fragmentation_curve]") {
            tree t(array_1d<index_t>{ 8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14 });
            array_1d<char> ground_truth{ 0, 0, 1, 1, 1, 2, 2, 2 };

            assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::DHamming);

            REQUIRE(assesser.optimal_number_of_regions() == 6);
            REQUIRE(almost_equal(assesser.optimal_score(), (8.0) / num_leaves(t)));

            auto res = assesser.fragmentation_curve();
            auto &res_scores = res.scores();
            auto res_k = res.num_regions_normalized();
            REQUIRE(3 == res.num_regions_ground_truth());

            array_1d<double> ref_scores{ 3, 5, 7, 7, 7, 8, 8, 8 };
            array_1d<double> ref_k{ 1, 2, 3, 4, 5, 6, 7, 8 };

            REQUIRE(res_scores == (hg_test::divided(ref_scores, num_leaves(t))));
            REQUIRE(hg::allclose(res_k, hg_test::divided(ref_k, 3)));
    }

    TEST_CASE("fragmentation curve Covering optimal cut", "[fragmentation_curve]") {
            tree t(array_1d<index_t>{ 8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14 });
            array_1d<char> ground_truth{ 0, 0, 1, 1, 1, 2, 2, 2 };

            assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::DCovering);

            REQUIRE(assesser.optimal_number_of_regions() == 3);
            REQUIRE(almost_equal(assesser.optimal_score(), (5 + 4.0 / 3) / num_leaves(t)));

            auto res = assesser.fragmentation_curve();
            auto &res_scores = res.scores();
            auto &res_k = res.num_regions();
            REQUIRE(3 == res.num_regions_ground_truth());

            array_1d<double> ref_scores{ 3, 5, 5 + 4.0 / 3, 5 + 2.0 / 3, 4 + 2.0 / 3, 2 + 8.0 / 3, 4, 3 };
            array_1d<size_t> ref_k{ 1, 2, 3, 4, 5, 6, 7, 8 };

            REQUIRE(hg::allclose(res_scores, (hg_test::divided(ref_scores, num_leaves(t)))));
            REQUIRE(res_k == ref_k);
    }

    TEST_CASE("fragmentation curve BCE optimal cut, optimal partition", "[fragmentation_curve]") {
         tree t(array_1d<index_t>{ 8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14 });
            array_1d<char> ground_truth{ 0, 0, 1, 1, 1, 2, 2, 2 };

            assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::BCE);

            std::vector<array_1d<index_t>> optimal_partitions
            {
                { 0, 0, 0, 0, 0, 0, 0, 0 },
                { 0, 0, 0, 0, 1, 1, 1, 1 },
                { 0, 0, 1, 1, 2, 2, 2, 2 },
                { 0, 0, 1, 1, 2, 2, 2, 3 },
                { 0, 0, 1, 1, 2, 2, 3, 4 },
                { 0, 0, 1, 1, 2, 3, 4, 5 },
                { 0, 0, 1, 2, 3, 4, 5, 6 },
                { 0, 1, 2, 3, 4, 5, 6, 7 }
            };

            REQUIRE(is_in_bijection(optimal_partitions[2], assesser.optimal_partition()));

            for (index_t i = 0; i < (index_t) optimal_partitions.size(); i++) {
                REQUIRE(is_in_bijection(optimal_partitions[i], assesser.optimal_partition(i + 1)));
            }
    }

    TEST_CASE("straightened altitudes BCE optimal cut", "[fragmentation_curve]") {

            tree t(array_1d<index_t>{ 8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14 });
            array_1d<char> ground_truth{ 0, 0, 1, 1, 1, 2, 2, 2 };

            assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::BCE);

            auto altitudes = assesser.straightened_altitudes(false);
            array_1d<double> ref_scores{
                2.75, 4.5, 2 + 4.0 / 3 + 2.5, 2 + 4.0 / 3 + 2, 2 + 4.0 / 3 + 4.0 / 3,
                        2 + 4.0 / 3 + 4.0 / 3, 4, 3
            };

            std::vector<array_1d<index_t>> optimal_partitions
            {
                { 0, 0, 0, 0, 0, 0, 0, 0 },
                { 0, 0, 0, 0, 1, 1, 1, 1 },
                { 0, 0, 1, 1, 2, 2, 2, 2 },
                { 0, 0, 1, 1, 2, 2, 2, 3 },
                { 0, 0, 1, 1, 2, 2, 3, 4 },
                { 0, 0, 1, 1, 2, 2, 3, 4 },
                { 0, 0, 1, 2, 3, 4, 5, 6 },
                { 0, 1, 2, 3, 4, 5, 6, 7 }
            };

            auto sorted = hg_test::sort<double>(altitudes);

            for (index_t i = 0; i < (index_t) optimal_partitions.size(); i++) {
                auto tmp = labelisation_horizontal_cut_from_threshold(t,
                                                                      altitudes,
                                                                      sorted(root(t) - i));
                REQUIRE(is_in_bijection(optimal_partitions[i], tmp));
            }
    }

    TEST_CASE("fragmentation curve DHaming horizontal cut", "[fragmentation_curve]") {
         hg::tree tree{
                array_1d<index_t>{11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18}
            };
            array_1d<int> altitudes{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3 };
            array_1d<int> ground_truth{ 3, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2 };


            auto res = assess_fragmentation_horizontal_cut(tree,
            altitudes,
            ground_truth,
            scorer_partition_DHamming());
            auto &res_scores = res.scores();
            auto &res_k = res.num_regions();

            array_1d<double> ref_scores{ 4.0, 8.0, 9.0, 10.0 };
            array_1d<double> ref_k{ 1, 3, 4, 9 };

            REQUIRE(res.num_regions_ground_truth() == 3);
            REQUIRE(hg::allclose(res_scores, hg_test::divided(ref_scores, num_leaves(tree))));
            REQUIRE(res_k == (ref_k));
    }

    TEST_CASE("fragmentation curve DHaming horizontal cut on rag", "[fragmentation_curve]") {
            hg::tree tree{
                array_1d<index_t>{9, 9, 9, 10, 10, 13, 12, 11, 11, 14, 13, 12, 15, 14, 15, 15}
            };
            array_1d<int> altitudes{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 3, 1, 2, 3 };
            array_1d<int> ground_truth{ 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2 };
            array_1d<index_t> vertex_map{ 0, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8 };

            auto res = assess_fragmentation_horizontal_cut(tree,
            altitudes,
            ground_truth,
            scorer_partition_DHamming(),
            vertex_map);
            auto &res_scores = res.scores();
            auto &res_k = res.num_regions();

            array_1d<double> ref_scores{ 4.0, 8.0, 9.0, 10.0 };
            array_1d<double> ref_k{ 1, 3, 4, 9 };

            REQUIRE(hg::allclose(res_scores, hg_test::divided(ref_scores, 11)));
            REQUIRE(res_k == ref_k);
    }

    TEST_CASE("fragmentation curve all measures horizontal cut", "[fragmentation_curve]") {
        // same values as the Python test test_assess_fragmentation_curve_all_measures_horizontal_cut
        hg::tree tree{array_1d<index_t>{11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18}};
        array_1d<int> altitudes{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3};
        array_1d<int> ground_truth{0, 0, 0, 0, 3, 3, 3, 1, 1, 1, 1}; // label 2 unused
        array_1d<double> ref_k{1, 3, 4, 9};

        auto check = [&](const auto &scorer, const array_1d<double> &ref_scores) {
            auto res = assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, scorer);
            REQUIRE(res.num_regions_ground_truth() == 3);
            REQUIRE(res.num_regions() == ref_k);
            REQUIRE(hg::allclose(hg_test::multiplied(res.scores(), 11.0), ref_scores, 1e-14));
            auto normalized = res.num_regions_normalized();
            static_assert(std::is_same<decltype(normalized), array_1d<double>>::value, "");
            REQUIRE(normalized == array_1d<double>{1.0 / 3, 3.0 / 3, 4.0 / 3, 9.0 / 3});
            auto pos = std::max_element(ref_scores.begin(), ref_scores.end()) - ref_scores.begin();
            REQUIRE(res.optimal_score() == res.scores()(pos));
            REQUIRE(res.optimal_number_of_regions() == ref_k(pos));
        };
        check(scorer_partition_BCE(), {3.727272727272727, 5.666666666666666, 6.166666666666666, 3.5});
        check(scorer_partition_DHamming(), {4, 8, 9, 10});
        check(scorer_partition_DCovering(), {4, 6.199999999999999, 5.95, 3.366666666666667});
    }

    TEST_CASE("fragmentation curve all measures optimal cut", "[fragmentation_curve]") {
        // same values as the Python test test_assess_fragmentation_curve_all_measures_optimal_cut_non_contiguous_labels
        hg::tree t{array_1d<index_t>{8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14}};
        array_1d<int> ground_truth{0, 0, 3, 3, 3, 1, 1, 1}; // label 2 unused
        array_1d<double> ref_k{1, 2, 3, 4, 5, 6, 7, 8};

        auto check = [&](optimal_cut_measure measure, const array_1d<double> &ref_scores, size_t optimal_k) {
            assesser_fragmentation_optimal_cut assesser(t, ground_truth, measure);
            auto res = assesser.fragmentation_curve();
            REQUIRE(res.num_regions_ground_truth() == 3);
            REQUIRE(res.num_regions() == ref_k);
            REQUIRE(hg::allclose(hg_test::multiplied(res.scores(), 8.0), ref_scores, 1e-14));
            REQUIRE(hg::allclose(res.num_regions_normalized(), hg_test::divided(ref_k, 3.0), 1e-15));
            REQUIRE((size_t) assesser.optimal_number_of_regions() == optimal_k);
            REQUIRE(res.optimal_number_of_regions() == optimal_k);
            REQUIRE(assesser.optimal_score() == res.optimal_score());
        };
        check(optimal_cut_measure::BCE,
              {2.75, 4.5, 5.833333333333333, 5.333333333333333, 4.666666666666666, 4.666666666666666, 4, 3}, 3);
        check(optimal_cut_measure::DHamming, {3, 5, 7, 7, 7, 8, 8, 8}, 6);
        check(optimal_cut_measure::DCovering,
              {3, 5, 6.333333333333333, 5.666666666666666, 4.666666666666666, 4.666666666666666, 4, 3}, 3);
    }

    TEST_CASE("fragmentation curve optimal cut on rag, all measures", "[fragmentation_curve]") {
        // a tree on a rag whose vertex map is the identity gives the same curves as the tree on the pixels
        hg::tree t{array_1d<index_t>{8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14}};
        array_1d<int> ground_truth{0, 0, 3, 3, 3, 1, 1, 1};
        array_1d<index_t> vertex_map = hg::arange<index_t>(8);

        for (auto measure: {optimal_cut_measure::BCE, optimal_cut_measure::DHamming, optimal_cut_measure::DCovering}) {
            assesser_fragmentation_optimal_cut a_rag(t, ground_truth, measure, vertex_map);
            assesser_fragmentation_optimal_cut a_pixels(t, ground_truth, measure);
            auto c_rag = a_rag.fragmentation_curve();
            auto c_pixels = a_pixels.fragmentation_curve();
            REQUIRE(c_rag.num_regions() == c_pixels.num_regions());
            REQUIRE(c_rag.scores() == c_pixels.scores());
            REQUIRE(a_rag.optimal_number_of_regions() == a_pixels.optimal_number_of_regions());
            REQUIRE(a_rag.straightened_altitudes() == a_pixels.straightened_altitudes());
        }
    }

    TEMPLATE_TEST_CASE("fragmentation curve optimal score, empty curve and NaN", "[fragmentation_curve]",
                       float, double) {
        using curve_t = hg::fragmentation_curve<TestType>;
        // empty curve: the lowest value of the type
        curve_t empty_curve(hg::empty<TestType>({0}), hg::empty<TestType>({0}), 3);
        REQUIRE(empty_curve.optimal_score() == std::numeric_limits<TestType>::lowest());

        curve_t curve(array_1d<TestType>{1, 2, 3}, array_1d<TestType>{0.5, 0.75, 0.25}, 3);
        REQUIRE(curve.optimal_score() == TestType(0.75));

        // a NaN score propagates, wherever it is
        const TestType nan = std::numeric_limits<TestType>::quiet_NaN();
        for (const auto &scores: {array_1d<TestType>{0.5, nan, 0.25},
                                  array_1d<TestType>{nan, 0.5, 0.25},
                                  array_1d<TestType>{0.5, 0.25, nan}}) {
            curve_t nan_curve(array_1d<TestType>{1, 2, 3}, array_1d<TestType>(scores), 3);
            REQUIRE(std::isnan(nan_curve.optimal_score()));
        }
    }

    TEST_CASE("fragmentation curve optimal number of regions, empty curve", "[fragmentation_curve]") {
        fragmentation_curve<double> empty_curve(hg::empty<double>({0}), hg::empty<double>({0}), 3);
        REQUIRE(empty_curve.optimal_number_of_regions() == 0);

        // horizontal cuts with max_regions == 0: empty curve
        hg::tree t(array_1d<index_t>{11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18});
        array_1d<int> altitudes{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3};
        array_1d<int> ground_truth{3, 3, 3, 3, 1, 1, 1, 2, 2, 2, 2};
        auto curve = assess_fragmentation_horizontal_cut(t, altitudes, ground_truth,
                                                         scorer_partition_BCE(), {}, 0);
        REQUIRE(curve.scores().size() == 0);
        REQUIRE(curve.optimal_number_of_regions() == 0);
    }

    TEST_CASE("fragmentation optimal cut, max_regions", "[fragmentation_curve]") {
        tree t(array_1d<index_t>{8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14});
        array_1d<char> ground_truth{0, 0, 1, 1, 1, 2, 2, 2};
        REQUIRE_THROWS(assesser_fragmentation_optimal_cut(t, ground_truth, optimal_cut_measure::BCE, {}, 0));

        assesser_fragmentation_optimal_cut assesser(t, ground_truth, optimal_cut_measure::BCE, {}, 1);
        REQUIRE(assesser.optimal_number_of_regions() == 1);
        REQUIRE(almost_equal(assesser.optimal_score(), 2.75 / num_leaves(t)));
        REQUIRE(assesser.fragmentation_curve().scores().size() == 1);
    }
    namespace {
        // strictly increasing, sparse relabelling of the labels 0 to 3
        template<typename T>
        array_1d<T> sparse_labels(const array_1d<int> &labels) {
            const T values[] = {3, (T) 1000000000000ll, (T) ((uint64_t) 1 << 62), std::numeric_limits<T>::max()};
            array_1d<T> result = array_1d<T>::from_shape({labels.size()});
            for (index_t i = 0; i < labels.size(); i++) {
                result(i) = values[labels(i)];
            }
            return result;
        }
    }

    TEMPLATE_TEST_CASE("fragmentation curve horizontal cut, sparse labels", "[fragmentation_curve]",
                       int64_t, uint64_t) {
        hg::tree tree{array_1d<index_t>{11, 11, 11, 12, 12, 16, 13, 13, 13, 14, 14, 17, 16, 15, 15, 18, 17, 18, 18}};
        array_1d<int> altitudes{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 3, 1, 2, 3};
        array_1d<int> ground_truth{0, 0, 0, 0, 3, 3, 3, 1, 1, 1, 1};
        auto sparse_ground_truth = sparse_labels<TestType>(ground_truth);

        hg::tree tree_rag{array_1d<index_t>{9, 9, 9, 10, 10, 13, 12, 11, 11, 14, 13, 12, 15, 14, 15, 15}};
        array_1d<int> altitudes_rag{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 3, 1, 2, 3};
        array_1d<int> ground_truth_rag{0, 0, 0, 0, 1, 1, 1, 3, 3, 3, 3};
        auto sparse_ground_truth_rag = sparse_labels<TestType>(ground_truth_rag);
        array_1d<index_t> vertex_map{0, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8};

        auto check = [&](const auto &scorer) {
            auto ref = assess_fragmentation_horizontal_cut(tree, altitudes, ground_truth, scorer);
            auto res = assess_fragmentation_horizontal_cut(tree, altitudes, sparse_ground_truth, scorer);
            REQUIRE(res.num_regions() == ref.num_regions());
            REQUIRE(res.scores() == ref.scores());
            REQUIRE(res.num_regions_ground_truth() == 3);

            auto ref_rag = assess_fragmentation_horizontal_cut(tree_rag, altitudes_rag, ground_truth_rag, scorer,
                                                               vertex_map);
            auto res_rag = assess_fragmentation_horizontal_cut(tree_rag, altitudes_rag, sparse_ground_truth_rag,
                                                               scorer, vertex_map);
            REQUIRE(res_rag.num_regions() == ref_rag.num_regions());
            REQUIRE(res_rag.scores() == ref_rag.scores());
            REQUIRE(res_rag.num_regions_ground_truth() == 3);
        };
        check(scorer_partition_BCE());
        check(scorer_partition_DHamming());
        check(scorer_partition_DCovering());
    }

    TEMPLATE_TEST_CASE("fragmentation curve optimal cut, sparse labels", "[fragmentation_curve]",
                       int64_t, uint64_t) {
        hg::tree t{array_1d<index_t>{8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14}};
        array_1d<int> ground_truth{0, 0, 3, 3, 3, 1, 1, 1};
        auto sparse_ground_truth = sparse_labels<TestType>(ground_truth);
        array_1d<index_t> vertex_map = hg::arange<index_t>(8);

        for (auto measure: {optimal_cut_measure::BCE, optimal_cut_measure::DHamming, optimal_cut_measure::DCovering}) {
            assesser_fragmentation_optimal_cut ref(t, ground_truth, measure);
            for (const auto &vm: {array_1d<index_t>{}, vertex_map}) {
                assesser_fragmentation_optimal_cut res(t, sparse_ground_truth, measure, vm);
                auto c_ref = ref.fragmentation_curve();
                auto c_res = res.fragmentation_curve();
                REQUIRE(c_res.num_regions() == c_ref.num_regions());
                REQUIRE(c_res.scores() == c_ref.scores());
                REQUIRE(c_res.num_regions_ground_truth() == 3);
                REQUIRE(res.optimal_number_of_regions() == ref.optimal_number_of_regions());
                REQUIRE(res.optimal_score() == ref.optimal_score());
                REQUIRE(res.optimal_partition() == ref.optimal_partition());
                REQUIRE(res.optimal_partition(5) == ref.optimal_partition(5));
                REQUIRE(res.straightened_altitudes() == ref.straightened_altitudes());
            }
        }
    }

    TEST_CASE("fragmentation curves, negative labels", "[fragmentation_curve]") {
        hg::tree t{array_1d<index_t>{8, 8, 9, 9, 10, 10, 11, 13, 12, 12, 11, 13, 14, 14, 14}};
        array_1d<double> altitudes{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 3, 4, 5};
        array_1d<int> ground_truth{0, 0, 1, 1, 1, -1, 2, 2};
        array_1d<index_t> vertex_map = hg::arange<index_t>(8);
        REQUIRE_THROWS(assesser_fragmentation_optimal_cut(t, ground_truth, optimal_cut_measure::BCE));
        REQUIRE_THROWS(assesser_fragmentation_optimal_cut(t, ground_truth, optimal_cut_measure::BCE, vertex_map));
        REQUIRE_THROWS(assess_fragmentation_horizontal_cut(t, altitudes, ground_truth, scorer_partition_BCE()));
        REQUIRE_THROWS(assess_fragmentation_horizontal_cut(t, altitudes, ground_truth, scorer_partition_BCE(),
                                                           vertex_map));
    }
    TEST_CASE("fragmentation curves, empty inputs", "[fragmentation_curve]") {
        hg::tree t(array_1d<index_t>::from_shape({0}));
        array_1d<double> altitudes = array_1d<double>::from_shape({0});
        array_1d<int> ground_truth = array_1d<int>::from_shape({0});
        REQUIRE_THROWS(assesser_fragmentation_optimal_cut(t, ground_truth, optimal_cut_measure::BCE));
        REQUIRE_THROWS(assess_fragmentation_horizontal_cut(t, altitudes, ground_truth, scorer_partition_BCE()));
    }

    namespace {
        // Horizontal-cut fragmentation curve computed with the dense node x label matrix of the card intersections
        // of the tree nodes with the ground-truth regions, each cut being scored on its rows.
        template<typename tree_t, typename T1, typename T2, typename scorer_t>
        auto reference_horizontal_cut(const tree_t &tree,
                                      const array_1d<T1> &altitudes,
                                      const array_1d<T2> &ground_truth,
                                      const scorer_t &scorer,
                                      const array_1d<index_t> &vertex_map,
                                      size_t max_regions) {
            max_regions = (std::min)(max_regions, static_cast<size_t>(num_leaves(tree)));
            const auto compact = partition_internal::compact_labels<T2>(ground_truth);
            const auto &labels = compact.first;
            const size_t k = (size_t) compact.second;
            array_2d<index_t> card_leaves({num_leaves(tree), k}, 0);
            for (index_t i = 0; i < (index_t) ground_truth.size(); i++) {
                card_leaves(vertex_map.size() > 1 ? vertex_map(i) : i, labels(i))++;
            }
            array_2d<double> card = hg::cast<double>(accumulate_sequential(tree, card_leaves, accumulator_sum()));

            auto explorer = make_horizontal_cut_explorer(tree, altitudes);
            auto &cuts = explorer.num_regions_cuts();
            index_t num_cuts = std::upper_bound(cuts.begin(), cuts.end(), (index_t) max_regions) - cuts.begin();
            array_1d<double> scores = hg::empty<double>({(size_t) num_cuts});
            array_1d<double> num_regions = hg::empty<double>({(size_t) num_cuts});
            for (index_t c = 0; c < num_cuts; c++) {
                auto hc = explorer.horizontal_cut_from_index(c);
                auto cut = array_2d<double>::from_shape({hc.nodes.size(), k});
                for (index_t r = 0; r < (index_t) hc.nodes.size(); r++) {
                    for (index_t j = 0; j < (index_t) k; j++) {
                        cut(r, j) = card(hc.nodes(r), j);
                    }
                }
                scores(c) = scorer.score(cut);
                num_regions(c) = (double) cuts[c];
            }
            size_t num_regions_ground_truth = 0;
            for (index_t j = 0; j < (index_t) k; j++) {
                num_regions_ground_truth += card(root(tree), j) != 0;
            }
            return fragmentation_curve<>(std::move(num_regions), std::move(scores), num_regions_ground_truth);
        }

        bool bit_equal(const array_1d<double> &a, const array_1d<double> &b) {
            if (a.size() != b.size()) {
                return false;
            }
            for (index_t i = 0; i < (index_t) a.size(); i++) {
                uint64_t x, y;
                std::memcpy(&x, &a(i), sizeof(double));
                std::memcpy(&y, &b(i), sizeof(double));
                if (x != y) {
                    return false;
                }
            }
            return true;
        }

        // a scorer without row terms, evaluated on dense matrices
        template<typename scorer_t>
        struct dense_only_scorer {
            template<typename T>
            auto score(const array_2d<T> &card_intersection) const {
                return scorer_t::template score<T>(card_intersection);
            }
        };

        static_assert(!partition_internal::has_row_term<dense_only_scorer<scorer_partition_BCE>>, "");

        struct test_tree {
            std::string name;
            tree t;
            array_1d<double> altitudes;
            array_1d<index_t> vertex_map; // {} if the tree leaves are the base vertices
            index_t num_elements;
        };

        // node heights: increasing along the branches, generally not sorted by index
        array_1d<double> heights(const tree &t) {
            t.compute_children();
            array_1d<double> h({num_vertices(t)}, 0);
            for (auto i: leaves_to_root_iterator(t, leaves_it::exclude)) {
                for (auto c: children_iterator(i, t)) {
                    h(i) = (std::max)(h(i), h(c) + 1);
                }
            }
            return h;
        }

        std::vector<test_tree> make_test_trees() {
            hg_test::random_seed(12);
            std::vector<test_tree> trees;
            const index_t height = 10;
            const index_t width = 11;
            const index_t n = height * width;
            auto g = get_4_adjacency_graph({height, width});

            array_1d<double> edge_weights = hg_test::random_uniform<double>({num_edges(g)});
            auto bpt = bpt_canonical(g, edge_weights);
            bpt.tree.compute_children();
            trees.push_back({"bpt", bpt.tree, bpt.altitudes, {}, n});
            auto unsorted = heights(bpt.tree);
            bool sorted = true;
            for (index_t i = 1; i < (index_t) unsorted.size(); i++) {
                sorted = sorted && unsorted(i - 1) <= unsorted(i);
            }
            REQUIRE(!sorted);
            trees.push_back({"bpt unsorted altitudes", bpt.tree, unsorted, {}, n});

            array_1d<double> quantized_weights = hg_test::random_randint<double>({num_edges(g)}, 0, 4);
            auto ws = watershed_hierarchy_by_area(g, quantized_weights);
            trees.push_back({"watershed by area", ws.tree, hg::cast<double>(ws.altitudes), {}, n});

            array_1d<int> levels = hg_test::random_randint<int>({(size_t) n}, 0, 16);
            auto mt = component_tree_max_tree(g, levels);
            array_1d<double> mt_altitudes({num_vertices(mt.tree)}, 0);
            for (index_t i = num_leaves(mt.tree); i < (index_t) num_vertices(mt.tree); i++) {
                mt_altitudes(i) = 16 - mt.altitudes(i);
            }
            trees.push_back({"max-tree", mt.tree, mt_altitudes, {}, n});

            // tree on a rag of 3 x 3 blocks
            auto blocks = array_1d<index_t>::from_shape({(size_t) n});
            for (index_t i = 0; i < n; i++) {
                blocks(i) = (i / width / 3) * 4 + (i % width) / 3;
            }
            auto rag = make_region_adjacency_graph_from_labelisation(g, blocks);
            array_1d<double> rag_weights = hg_test::random_uniform<double>({num_edges(rag.rag)});
            auto rag_bpt = bpt_canonical(rag.rag, rag_weights);
            trees.push_back({"rag bpt", rag_bpt.tree, rag_bpt.altitudes, rag.vertex_map, n});
            auto rag_ws = watershed_hierarchy_by_area(rag.rag, hg_test::random_randint<double>({num_edges(rag.rag)}, 0, 3));
            trees.push_back({"rag watershed", rag_ws.tree, hg::cast<double>(rag_ws.altitudes), rag.vertex_map, n});
            // the region of the first base vertex is mapped to another region: leaf without base vertex
            array_1d<index_t> unmapped = rag.vertex_map;
            const index_t empty_region = unmapped(0);
            const index_t other_region = unmapped(n - 1);
            for (auto &v: unmapped) {
                if (v == empty_region) {
                    v = other_region;
                }
            }
            trees.push_back({"rag bpt unmapped region", rag_bpt.tree, rag_bpt.altitudes, unmapped, n});

            // flat root with 60 children: single leaves, single-child nodes and small binary subtrees
            {
                std::vector<index_t> parents;
                std::vector<index_t> group_of_leaf;
                const index_t num_groups = 60;
                for (index_t gi = 0; gi < num_groups; gi++) {
                    for (index_t j = 0; j < 1 + gi % 3; j++) {
                        group_of_leaf.push_back(gi);
                    }
                }
                const index_t nl = (index_t) group_of_leaf.size();
                // one internal node per group with at least two leaves, and for groups with one leaf in
                // 2 cases out of 3, a single-child node
                std::vector<index_t> group_node(num_groups, invalid_index);
                index_t next = nl;
                std::vector<double> alts(nl, 0);
                for (index_t gi = 0; gi < num_groups; gi++) {
                    if (gi % 3 != 0 || gi % 2 == 0) {
                        group_node[gi] = next++;
                        alts.push_back(1);
                    }
                }
                const index_t root_node = next++;
                alts.push_back(2);
                parents.resize(next);
                for (index_t i = 0; i < nl; i++) {
                    auto gn = group_node[group_of_leaf[i]];
                    parents[i] = (gn == invalid_index) ? root_node : gn;
                }
                for (index_t gi = 0; gi < num_groups; gi++) {
                    if (group_node[gi] != invalid_index) {
                        parents[group_node[gi]] = root_node;
                    }
                }
                parents[root_node] = root_node;
                auto parent_array = array_1d<index_t>::from_shape({parents.size()});
                std::copy(parents.begin(), parents.end(), parent_array.begin());
                auto alt_array = array_1d<double>::from_shape({alts.size()});
                std::copy(alts.begin(), alts.end(), alt_array.begin());
                tree flat(parent_array);
                flat.compute_children();
                REQUIRE(num_children(root(flat), flat) >= 50);
                trees.push_back({"flat root", flat, alt_array, {}, nl});
            }
            return trees;
        }

        std::vector<array_1d<int64_t>> make_test_labels(index_t n) {
            std::vector<array_1d<int64_t>> result;
            result.push_back(array_1d<int64_t>({(size_t) n}, 0)); // k = 1
            result.push_back(hg_test::random_randint<int64_t>({(size_t) n}, 0, 3));
            // sparse labels below n / 2
            array_1d<int64_t> half = hg_test::random_randint<int64_t>({(size_t) n}, 0, n / 2);
            for (auto &v: half) {
                v = v * 1000 + 7;
            }
            result.push_back(half);
            result.push_back(hg::cast<int64_t>(hg_test::random_permutation(n))); // k = n
            return result;
        }
    }

    TEST_CASE("fragmentation curve horizontal cut, comparison with the dense algorithm", "[fragmentation_curve]") {
        auto trees = make_test_trees();
        for (const auto &tt: trees) {
            for (const auto &labels: make_test_labels(tt.num_elements)) {
                for (size_t max_regions: {0, 1, 2, 5, 200}) {
                    INFO(tt.name << ", max_regions " << max_regions);
                    auto check = [&](const auto &scorer) {
                        auto ref = reference_horizontal_cut(tt.t, tt.altitudes, labels, scorer, tt.vertex_map,
                                                            max_regions);
                        auto res = assess_fragmentation_horizontal_cut(tt.t, tt.altitudes, labels, scorer,
                                                                       tt.vertex_map, max_regions);
                        REQUIRE(res.num_regions() == ref.num_regions());
                        REQUIRE(bit_equal(res.scores(), ref.scores()));
                        REQUIRE(res.num_regions_ground_truth() == ref.num_regions_ground_truth());
                        return res;
                    };
                    auto check_custom = [&](const auto &scorer) {
                        using scorer_t = std::decay_t<decltype(scorer)>;
                        auto res = check(scorer);
                        auto res_custom = check(dense_only_scorer<scorer_t>());
                        REQUIRE(bit_equal(res.scores(), res_custom.scores()));
                    };
                    check_custom(scorer_partition_BCE());
                    check_custom(scorer_partition_DHamming());
                    check_custom(scorer_partition_DCovering());
                }
            }
        }
    }

    TEST_CASE("fragmentation curve horizontal cut, one label per leaf", "[fragmentation_curve]") {
        // perfect binary tree with 2^16 leaves, altitude = depth of the subtree
        const index_t depth = 16;
        const index_t nl = (index_t) 1 << depth;
        const index_t num_nodes = 2 * nl - 1;
        auto parents = array_1d<index_t>::from_shape({(size_t) num_nodes});
        auto altitudes = array_1d<int>::from_shape({(size_t) num_nodes});
        index_t level_start = 0;
        for (index_t level = 0, level_size = nl; level < depth; level++, level_size /= 2) {
            for (index_t j = 0; j < level_size; j++) {
                parents(level_start + j) = level_start + level_size + j / 2;
                altitudes(level_start + j) = (int) level;
            }
            level_start += level_size;
        }
        parents(num_nodes - 1) = num_nodes - 1;
        altitudes(num_nodes - 1) = (int) depth;
        tree t(parents);
        array_1d<int64_t> labels = hg::arange<int64_t>(nl);

        array_1d<double> ref_num_regions{1, 2, 4, 8, 16, 32, 64, 128};
        auto check = [&](const auto &scorer, bool exact) {
            auto res = assess_fragmentation_horizontal_cut(t, altitudes, labels, scorer);
            REQUIRE(res.num_regions_ground_truth() == (size_t) nl);
            REQUIRE(res.num_regions() == ref_num_regions);
            auto expected = hg_test::divided(ref_num_regions, (double) nl);
            if (exact) {
                REQUIRE(res.scores() == expected);
            } else {
                REQUIRE(hg::allclose(res.scores(), expected, 1e-12));
            }
        };
        check(scorer_partition_DHamming(), true);
        check(scorer_partition_BCE(), false);
        check(scorer_partition_DCovering(), false);
    }

    TEST_CASE("fragmentation curve horizontal cut, invalid inputs", "[fragmentation_curve]") {
        hg::tree tree_rag{array_1d<index_t>{9, 9, 9, 10, 10, 13, 12, 11, 11, 14, 13, 12, 15, 14, 15, 15}};
        array_1d<int> altitudes_rag{0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 3, 1, 2, 3};
        array_1d<int> ground_truth{0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2};
        array_1d<index_t> vertex_map{0, 1, 2, 3, 4, 5, 6, 6, 6, 7};
        // vertex map size does not match the ground truth size
        REQUIRE_THROWS(assess_fragmentation_horizontal_cut(tree_rag, altitudes_rag, ground_truth,
                                                           scorer_partition_BCE(), vertex_map));
        // without vertex map, the ground truth must have one label per leaf
        REQUIRE_THROWS(assess_fragmentation_horizontal_cut(tree_rag, altitudes_rag, ground_truth,
                                                           scorer_partition_BCE()));
    }
}
