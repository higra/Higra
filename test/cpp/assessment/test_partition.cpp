/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Contributor(s) : Benjamin Perret                                         *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

#include "higra/assessment/partition.hpp"
#include "../test_utils.hpp"
#include <random>

namespace test_partition {

    using namespace hg;
 
    TEST_CASE("cardinal of intersections", "[assessment_partition]") {
            array_1d<int> candidate{ 0, 0, 0, 1, 1, 1, 2, 2, 2 };
            array_1d<int> gt1{ 0, 0, 1, 1, 1, 2, 2, 3, 3 };
            array_1d<int> gt2{ 0, 0, 0, 0, 1, 1, 1, 1, 1 };

            auto r = partition_internal::card_intersections(candidate, hg_test::stack(gt1, gt2));

            std::vector<array_2d<index_t>> ref =
            {
                {
                    { 2, 1, 0, 0 },
                    { 0, 2, 1, 0 },
                    { 0, 0, 1, 2 }
                },
                {
                    { 3, 0 },
                    { 1, 2 },
                    { 0, 3 }
                }
            };
            REQUIRE(r.size() == ref.size());
            for (int i = 0; i < (int)ref.size(); i++) {
                REQUIRE((ref[i] == r[i]));
            }
    }

    TEST_CASE("assess partition BCE", "[assessment_partition]") {
            array_1d<int> candidate{ 0, 0, 0, 1, 1, 1, 2, 2, 2 };
            array_1d<int> gt1{ 0, 0, 1, 1, 1, 2, 2, 3, 3 };
            array_1d<int> gt2{ 0, 0, 0, 0, 1, 1, 1, 1, 1 };

            auto bce1 = assess_partition(candidate, gt1, scorer_partition_BCE());
            double s1 = 5.0 / 9;
            REQUIRE(s1 == bce1);

            auto bce2 = assess_partition(candidate, gt2, scorer_partition_BCE());
            double s2 = (9.0 / 4 + 1.0 / 4 + 4.0 / 5 + 9.0 / 5) / 9;
            REQUIRE(s2 == bce2);

            auto bce = assess_partition(candidate, hg_test::stack(gt1, gt2), scorer_partition_BCE());
            REQUIRE((s1 + s2) / 2.0 == bce);
    }

    TEST_CASE("assess partition DHaming", "[assessment_partition]") {
            array_1d<int> candidate{ 0, 0, 0, 1, 1, 1, 2, 2, 2 };
            array_1d<int> gt1{ 0, 0, 1, 1, 1, 2, 2, 3, 3 };
            array_1d<int> gt2{ 0, 0, 0, 0, 1, 1, 1, 1, 1 };

            auto dh1 = assess_partition(candidate, gt1, scorer_partition_DHamming());
            double s1 = 6.0 / 9;
            REQUIRE(s1 == dh1);

            auto dh2 = assess_partition(candidate, gt2, scorer_partition_DHamming());
            double s2 = 8.0 / 9;
            REQUIRE(s2 == dh2);

            auto dh = assess_partition(candidate, hg_test::stack(gt1, gt2), scorer_partition_DHamming());
            REQUIRE(almost_equal((s1 + s2) / 2.0, dh));
    }

    TEST_CASE("assess partition DCovering", "[assessment_partition]") {
            array_1d<int> candidate{ 0, 0, 0, 1, 1, 1, 2, 2, 2 };
            array_1d<int> gt1{ 0, 0, 1, 1, 1, 2, 2, 3, 3 };
            array_1d<int> gt2{ 0, 0, 0, 0, 1, 1, 1, 1, 1 };

            auto cov1 = assess_partition(candidate, gt1, scorer_partition_DCovering());
            double s1 = (2.0 + 1.5 + 2.0) / 9;
            REQUIRE(s1 == cov1);

            auto cov2 = assess_partition(candidate, gt2, scorer_partition_DCovering());
            double s2 = (9.0 / 4 + 1 + 9.0 / 5) / 9;
            REQUIRE(s2 == cov2);

            auto cov = assess_partition(candidate, hg_test::stack(gt1, gt2), scorer_partition_DCovering());
            REQUIRE(almost_equal((s1 + s2) / 2.0, cov));
    }

    TEST_CASE("assess partition non contiguous labels", "[assessment_partition]") {
        // same values as the Python test test_assess_partition_measures_non_contiguous_labels
        array_1d<int> candidate{0, 0, 1, 1, 1, 2, 2, 0, 2, 1, 1, 2};
        array_1d<int> gt1{1, 1, 1, 3, 3, 3, 3, 4, 4, 4, 1, 1}; // labels 0 and 2 unused
        array_1d<int> gt2{0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2}; // label 1 unused
        array_2d<int> gts = hg_test::stack(gt1, gt2);

        auto check = [&](const auto &scorer, double ref1, double ref2, double ref12) {
            REQUIRE(almost_equal(assess_partition(candidate, gt1, scorer), ref1, 1e-14));
            REQUIRE(almost_equal(assess_partition(candidate, gt2, scorer), ref2, 1e-14));
            REQUIRE(almost_equal(assess_partition(candidate, gts, scorer), ref12, 1e-14));
            // ground truths given as a view (rows 1 and 2 of a larger array)
            array_1d<int> gt0 = hg::zeros<int>({12});
            array_2d<int> gts_wide = hg_test::stack<int>({gt0, gt1, gt2, gt0});
            REQUIRE(almost_equal(assess_partition(candidate, gts_wide.slice(1, 3), scorer), ref12, 1e-14));
        };
        check(scorer_partition_BCE(), 0.3652777777777778, 0.4666666666666666, 0.4159722222222222);
        check(scorer_partition_DHamming(), 0.5, 0.75, 0.625);
        check(scorer_partition_DCovering(), 0.3134920634920635, 0.4523809523809524, 0.3829365079365079);
    }

    TEST_CASE("partition scorers on views and gathered matrices", "[assessment_partition]") {
        auto card_intersections = partition_internal::card_intersections<double>(array_1d<int>{0, 0, 1, 1, 1, 2, 2, 0, 2, 1, 1, 2},
                                                                                     array_1d<int>{1, 1, 1, 3, 3, 3, 3, 4, 4, 4, 1, 1});
        const array_2d<double> &ci = card_intersections[0];
        // the matrix as rows 1 to 3 of a larger one
        const index_t nr = ci.shape(0), nc = ci.shape(1);
        array_2d<double> big = hg::zeros<double>({nr + 2, nc});
        hg::assign(big.slice(1, nr + 1), ci);
        auto rows_view = big.slice(1, nr + 1);
        // rows gathered in another order, and the same matrix built element by element
        array_1d<index_t> rows{2, 0, 1};
        auto gathered = hg::take(ci, rows);
        array_2d<double> gathered_copy = hg::empty<double>({3, nc});
        for (index_t i = 0; i < 3; i++) {
            for (index_t j = 0; j < nc; j++) {
                gathered_copy(i, j) = ci(rows(i), j);
            }
        }

        auto check = [&](const auto &scorer, double ref) {
            REQUIRE(almost_equal(scorer.score(ci), ref, 1e-14));
            REQUIRE(scorer.score(rows_view) == scorer.score(ci));
            REQUIRE(scorer.score(ci.view()) == scorer.score(ci));
            REQUIRE(scorer.score(gathered) == scorer.score(gathered_copy));
        };
        check(scorer_partition_BCE(), 0.3652777777777778);
        check(scorer_partition_DHamming(), 0.5);
        check(scorer_partition_DCovering(), 0.3134920634920635);
    }

    TEMPLATE_TEST_CASE("partition scorers on small unsigned count matrices", "[assessment_partition]",
                       uint8_t, uint16_t) {
        // row and column sums exceed the element type: same scores as with int64_t
        std::vector<array_2d<int64_t>> matrices{
                {{200, 100}, {50, 200}},
                {{255, 255}, {255, 255}},
                {{200, 0},   {0, 250}},
                {{3, 0, 1},  {0, 4, 0}, {2, 0, 5}}};
        if (std::numeric_limits<TestType>::max() > 255) {
            matrices.push_back({{40000, 30000}, {1000, 40000}});
        }
        for (const auto &m: matrices) {
            array_2d<TestType> mt = hg::cast<TestType>(m);
            REQUIRE(scorer_partition_BCE::score(mt.view()) == scorer_partition_BCE::score(m.view()));
            REQUIRE(scorer_partition_DCovering::score(mt.view()) == scorer_partition_DCovering::score(m.view()));
            REQUIRE(scorer_partition_DHamming::score(mt.view()) == scorer_partition_DHamming::score(m.view()));
        }
        // integer division, as for other integer types
        array_2d<TestType> diagonal{{200, 0}, {0, 250}};
        REQUIRE(scorer_partition_DHamming::score(diagonal.view()) == 1);
        array_2d<TestType> m{{200, 100}, {50, 200}};
        REQUIRE(scorer_partition_BCE::score(m.view()) == 0);
        REQUIRE(scorer_partition_DCovering::score(m.view()) == 0);
        REQUIRE(scorer_partition_DHamming::score(m.view()) == 0);
        // DHamming returns the type of T / T
        static_assert(std::is_same<decltype(scorer_partition_DHamming::score(m.view())), int>::value, "");
    }

    TEST_CASE("partition scorers result values and types", "[assessment_partition]") {
        // integer types: integer division
        array_2d<int32_t> mi{{200, 100}, {50, 200}};
        array_2d<int64_t> ml{{3, 0, 1}, {0, 4, 0}, {2, 0, 5}};
        array_2d<uint64_t> mu{{200, 0}, {0, 250}};
        REQUIRE(scorer_partition_BCE::score(mi.view()) == 0);
        REQUIRE(scorer_partition_DCovering::score(mi.view()) == 0);
        REQUIRE(scorer_partition_DHamming::score(mi.view()) == 0);
        REQUIRE(scorer_partition_BCE::score(ml.view()) == 4.0 / 15);
        REQUIRE(scorer_partition_DCovering::score(ml.view()) == 4.0 / 15);
        REQUIRE(scorer_partition_DHamming::score(ml.view()) == 0);
        REQUIRE(scorer_partition_DHamming::score(mu.view()) == 1);
        static_assert(std::is_same<decltype(scorer_partition_DHamming::score(mi.view())), int32_t>::value, "");
        static_assert(std::is_same<decltype(scorer_partition_DHamming::score(ml.view())), int64_t>::value, "");
        static_assert(std::is_same<decltype(scorer_partition_DHamming::score(mu.view())), uint64_t>::value, "");
        static_assert(std::is_same<decltype(scorer_partition_BCE::score(mi.view())), double>::value, "");
        static_assert(std::is_same<decltype(scorer_partition_DCovering::score(mi.view())), double>::value, "");

        // floating point types: accumulated in their own type
        array_2d<double> md{{200, 100}, {50, 200}};
        array_2d<float> mf{{200, 100}, {50, 200}};
        REQUIRE(scorer_partition_BCE::score(md.view()) == 0.56363636363636349);
        REQUIRE(scorer_partition_DCovering::score(md.view()) == 0.5714285714285714);
        REQUIRE(scorer_partition_DHamming::score(md.view()) == 0.72727272727272729);
        REQUIRE(scorer_partition_BCE::score(mf.view()) == 0.56363641912286933);
        REQUIRE(scorer_partition_DCovering::score(mf.view()) == 0.57142855557528405);
        REQUIRE(scorer_partition_DHamming::score(mf.view()) == 0.72727274894714355f);
        static_assert(std::is_same<decltype(scorer_partition_DHamming::score(mf.view())), float>::value, "");
    }

    TEMPLATE_TEST_CASE("cardinal of intersections of empty unsigned labelisations", "[assessment_partition]",
                       uint8_t, uint64_t) {
        // no region in empty labelisations
        array_1d<TestType> empty = hg::empty<TestType>({0});
        auto r = partition_internal::card_intersections(empty, empty);
        REQUIRE(r.size() == 1);
        REQUIRE(r[0].shape(0) == 0);
        REQUIRE(r[0].shape(1) == 0);
    }

    TEMPLATE_TEST_CASE("compact labels", "[assessment_partition]", int8_t, uint8_t, int32_t, int64_t, uint64_t) {
        // largest label smaller than the number of elements (lookup table), unused labels 0 and 2
        array_1d<TestType> dense{3, 1, 1, 4, 3, 1};
        auto r = partition_internal::compact_labels(dense.view());
        REQUIRE(r.second == 3);
        REQUIRE((r.first == array_1d<index_t>{1, 0, 0, 2, 1, 0}));

        // largest label not smaller than the number of elements (sort)
        array_1d<TestType> large{5, 3, 3, 7, 5, 3};
        r = partition_internal::compact_labels(large.view());
        REQUIRE(r.second == 3);
        REQUIRE((r.first == array_1d<index_t>{1, 0, 0, 2, 1, 0}));

        // sparse case: largest value of the type
        const TestType big = std::numeric_limits<TestType>::max();
        array_1d<TestType> sparse{big, 0, 2, big, 2};
        r = partition_internal::compact_labels(sparse.view());
        REQUIRE(r.second == 3);
        REQUIRE((r.first == array_1d<index_t>{2, 0, 1, 2, 1}));

        // single label
        array_1d<TestType> single{big, big};
        r = partition_internal::compact_labels(single.view());
        REQUIRE(r.second == 1);
        REQUIRE((r.first == array_1d<index_t>{0, 0}));

        array_1d<TestType> empty = hg::empty<TestType>({0});
        r = partition_internal::compact_labels(empty.view());
        REQUIRE(r.second == 0);
        REQUIRE(r.first.size() == 0);

        if (std::is_signed<TestType>::value) {
            array_1d<TestType> negative{0, 1, (TestType) -1};
            REQUIRE_THROWS(partition_internal::compact_labels(negative.view()));
            array_1d<TestType> lowest{std::numeric_limits<TestType>::lowest(), big};
            REQUIRE_THROWS(partition_internal::compact_labels(lowest.view()));
        }
    }

    TEST_CASE("cardinal of intersections and assess partition with sparse labels", "[assessment_partition]") {
        array_1d<int64_t> candidate{0, 0, 0, 1, 1, 1, 2, 2, 2};
        array_2d<int64_t> ground_truths{{0, 0, 1, 1, 1, 2, 2, 3, 3},
                                        {0, 0, 0, 0, 1, 1, 1, 1, 1}};
        // strictly increasing, sparse relabelling
        auto sparse = [](int64_t v) {
            const int64_t values[] = {3, 1000000000000, (int64_t) 1 << 62, std::numeric_limits<int64_t>::max()};
            return values[v];
        };
        array_1d<int64_t> sparse_candidate = hg::empty_like(candidate);
        array_2d<int64_t> sparse_ground_truths = hg::empty_like(ground_truths);
        for (index_t i = 0; i < candidate.size(); i++) {
            sparse_candidate(i) = sparse(candidate(i));
        }
        for (index_t i = 0; i < ground_truths.size(); i++) {
            sparse_ground_truths.data()[i] = sparse(ground_truths.data()[i]);
        }

        auto ref = partition_internal::card_intersections(candidate, ground_truths);
        auto r = partition_internal::card_intersections(sparse_candidate, sparse_ground_truths);
        REQUIRE(r.size() == ref.size());
        for (size_t i = 0; i < ref.size(); i++) {
            REQUIRE((r[i] == ref[i]));
        }

        // unused labels are removed: same matrices as with compact labels
        array_1d<uint64_t> unused_candidate{2, 2, 2, 7, 7, 7, std::numeric_limits<uint64_t>::max(), 18446744073709551614ull,
                                            std::numeric_limits<uint64_t>::max()};
        auto r2 = partition_internal::card_intersections(unused_candidate, ground_truths.row(0));
        REQUIRE((r2[0] == array_2d<index_t>{{2, 1, 0, 0}, {0, 2, 1, 0}, {0, 0, 0, 1}, {0, 0, 1, 1}}));

        auto check = [&](const auto &scorer) {
            const auto s = assess_partition(candidate, ground_truths, scorer);
            REQUIRE(assess_partition(sparse_candidate, sparse_ground_truths, scorer) == s);
            REQUIRE(assess_partition(sparse_candidate, ground_truths, scorer) == s);
            REQUIRE(assess_partition(candidate, sparse_ground_truths, scorer) == s);
        };
        check(scorer_partition_BCE());
        check(scorer_partition_DHamming());
        check(scorer_partition_DCovering());
    }

    TEST_CASE("cardinal of intersections, small and large unused labels", "[assessment_partition]") {
        // 30 elements, candidate labels {0, 2, 5}, ground-truth labels {1, 3}: the matrix indexed by the labels
        // (6 x 4) has fewer than 30 elements
        array_1d<int64_t> candidate = array_1d<int64_t>::from_shape({30});
        array_1d<int64_t> ground_truth = array_1d<int64_t>::from_shape({30});
        const int64_t candidate_values[] = {0, 2, 5};
        const int64_t ground_truth_values[] = {1, 3};
        for (index_t i = 0; i < 30; i++) {
            candidate(i) = candidate_values[(i * 7) % 3];
            ground_truth(i) = ground_truth_values[(i / 3 + i) % 2];
        }
        array_1d<int64_t> compact_candidate = hg::empty_like(candidate);
        array_1d<int64_t> compact_ground_truth = hg::empty_like(ground_truth);
        array_1d<int64_t> large_candidate = hg::empty_like(candidate);
        array_1d<int64_t> large_ground_truth = hg::empty_like(ground_truth);
        for (index_t i = 0; i < 30; i++) {
            compact_candidate(i) = (candidate(i) == 0) ? 0 : ((candidate(i) == 2) ? 1 : 2);
            compact_ground_truth(i) = (ground_truth(i) == 1) ? 0 : 1;
            large_candidate(i) = candidate(i) * 1000000000000ll;
            large_ground_truth(i) = ground_truth(i) * 1000000000000ll;
        }

        auto ref = partition_internal::card_intersections(compact_candidate, compact_ground_truth);
        REQUIRE(ref[0].shape(0) == 3);
        REQUIRE(ref[0].shape(1) == 2);
        REQUIRE(hg::sum(ref[0]) == 30);
        // labels used directly, then unused rows and columns removed
        auto r1 = partition_internal::card_intersections(candidate, ground_truth);
        // labels relabelled
        auto r2 = partition_internal::card_intersections(large_candidate, large_ground_truth);
        auto r3 = partition_internal::card_intersections(candidate, large_ground_truth);
        REQUIRE((r1[0] == ref[0]));
        REQUIRE((r2[0] == ref[0]));
        REQUIRE((r3[0] == ref[0]));

        // unused labels kept: the matrix indexed by the labels
        auto r4 = partition_internal::card_intersections(candidate, ground_truth, false);
        REQUIRE(r4[0].shape(0) == 6);
        REQUIRE(r4[0].shape(1) == 4);
        REQUIRE((partition_internal::remove_empty_rows_and_columns(std::move(r4[0])) == ref[0]));
        auto r5 = partition_internal::card_intersections(large_candidate, large_ground_truth, false);
        REQUIRE((r5[0] == ref[0]));

        for (const auto &c: {candidate, large_candidate}) {
            for (const auto &g: {ground_truth, large_ground_truth}) {
                REQUIRE(assess_partition(c, g, scorer_partition_BCE()) ==
                        assess_partition(compact_candidate, compact_ground_truth, scorer_partition_BCE()));
                REQUIRE(assess_partition(c, g, scorer_partition_DCovering()) ==
                        assess_partition(compact_candidate, compact_ground_truth, scorer_partition_DCovering()));
                REQUIRE(assess_partition(c, g, scorer_partition_DHamming()) ==
                        assess_partition(compact_candidate, compact_ground_truth, scorer_partition_DHamming()));
            }
        }
    }

    TEST_CASE("assess partition with negative labels", "[assessment_partition]") {
        array_1d<int> labels{0, 0, 1, 1};
        array_1d<int> negative{0, 0, -1, 1};
        array_2d<int> negative_ground_truths{{0, 0, 1, 1}, {0, -5, 1, 1}};
        REQUIRE_THROWS(assess_partition(negative, labels, scorer_partition_BCE()));
        REQUIRE_THROWS(assess_partition(labels, negative, scorer_partition_BCE()));
        REQUIRE_THROWS(assess_partition(labels, negative_ground_truths, scorer_partition_DHamming()));
        REQUIRE_THROWS(assess_partition(labels, negative, scorer_partition_DCovering()));
    }

    TEMPLATE_TEST_CASE("partition scorers with empty rows or columns", "[assessment_partition]",
                       int64_t, uint8_t, double) {
        // the same partition, with an unused candidate label, an unused ground-truth label, or both
        std::vector<array_2d<TestType>> matrices{
                {{2, 0}, {0, 0}, {0, 2}},
                {{2, 0, 0}, {0, 0, 2}},
                {{2, 0, 0}, {0, 0, 0}, {0, 0, 2}}};
        for (const auto &m: matrices) {
            REQUIRE(scorer_partition_BCE::score(m.view()) == 1);
            REQUIRE(scorer_partition_DCovering::score(m.view()) == 1);
            REQUIRE(scorer_partition_DHamming::score(m.view()) == 1);
        }

        // empty rows and columns do not change the score of a non-trivial matrix
        array_2d<TestType> base{{3, 1}, {1, 5}};
        array_2d<TestType> padded{{3, 0, 1}, {0, 0, 0}, {1, 0, 5}};
        REQUIRE(scorer_partition_BCE::score(padded.view()) == scorer_partition_BCE::score(base.view()));
        REQUIRE(scorer_partition_DCovering::score(padded.view()) == scorer_partition_DCovering::score(base.view()));
        REQUIRE(scorer_partition_DHamming::score(padded.view()) == scorer_partition_DHamming::score(base.view()));

        // a matrix whose total is 0 is rejected, including matrices without rows or columns
        for (const auto &z: {array_2d<TestType>{{0, 0}, {0, 0}}, array_2d<TestType>{{0}},
                             array_2d<TestType>::from_shape({2, 0}), array_2d<TestType>::from_shape({0, 2}),
                             array_2d<TestType>::from_shape({0, 0})}) {
            REQUIRE_THROWS(scorer_partition_BCE::score(z.view()));
            REQUIRE_THROWS(scorer_partition_DCovering::score(z.view()));
            REQUIRE_THROWS(scorer_partition_DHamming::score(z.view()));
        }
    }

    TEST_CASE("assess partition degenerate inputs", "[assessment_partition]") {
        array_1d<int> candidate{0, 0, 2, 2};
        array_1d<int> ground_truth{0, 0, 1, 1};
        REQUIRE(assess_partition(candidate, ground_truth, scorer_partition_BCE()) == 1);
        REQUIRE(assess_partition(candidate, ground_truth, scorer_partition_DHamming()) == 1);
        REQUIRE(assess_partition(candidate, ground_truth, scorer_partition_DCovering()) == 1);
        REQUIRE(assess_partition(ground_truth, candidate, scorer_partition_BCE()) == 1);
        REQUIRE(assess_partition(ground_truth, candidate, scorer_partition_DHamming()) == 1);
        REQUIRE(assess_partition(ground_truth, candidate, scorer_partition_DCovering()) == 1);

        // several ground truths, one with unused labels
        array_2d<int> ground_truths{{0, 0, 1, 1}, {0, 0, 3, 3}};
        REQUIRE(assess_partition(candidate, ground_truths, scorer_partition_BCE()) == 1);
        REQUIRE(assess_partition(candidate, ground_truths, scorer_partition_DHamming()) == 1);
        REQUIRE(assess_partition(candidate, ground_truths, scorer_partition_DCovering()) == 1);

        // no ground truth
        array_2d<int> no_ground_truth = array_2d<int>::from_shape({0, 4});
        REQUIRE_THROWS(assess_partition(candidate, no_ground_truth, scorer_partition_BCE()));
        REQUIRE_THROWS(assess_partition(candidate, no_ground_truth, scorer_partition_DHamming()));
        REQUIRE_THROWS(assess_partition(candidate, no_ground_truth, scorer_partition_DCovering()));
        std::vector<array_2d<index_t>> no_matrix;
        REQUIRE_THROWS(assess_partition(no_matrix, scorer_partition_BCE()));
        REQUIRE_THROWS(assess_partition(no_matrix, scorer_partition_DHamming()));
        REQUIRE_THROWS(assess_partition(no_matrix, scorer_partition_DCovering()));

        array_1d<int> empty = hg::empty<int>({0});
        REQUIRE_THROWS(assess_partition(empty, empty, scorer_partition_BCE()));
        REQUIRE_THROWS(assess_partition(empty, empty, scorer_partition_DHamming()));
        REQUIRE_THROWS(assess_partition(empty, empty, scorer_partition_DCovering()));
    }

    namespace {
        using partition_internal::label_count;
        using partition_internal::row_term;

        /**
         * Score of a dense card intersection matrix computed with the row terms of its sparse rows: sum of the
         * terms in row order divided by the sum of the row sums in row order.
         */
        template<typename scorer_t>
        double score_from_row_terms(const array_2d<double> &m) {
            const index_t num_rows = m.shape(0);
            const index_t num_cols = m.shape(1);
            std::vector<double> col_sums((size_t) num_cols, 0.0);
            for (index_t j = 0; j < num_cols; j++) {
                for (index_t i = 0; i < num_rows; i++) {
                    col_sums[j] += m(i, j);
                }
            }
            double sum = 0.0;
            double total = 0.0;
            std::vector<label_count> row;
            for (index_t i = 0; i < num_rows; i++) {
                row.clear();
                double area = 0.0;
                for (index_t j = 0; j < num_cols; j++) {
                    if (m(i, j) != 0) {
                        row.push_back({j, (index_t) m(i, j)});
                        area += m(i, j);
                    }
                }
                sum += row_term<scorer_t>::term(row.data(), row.data() + row.size(), area, col_sums.data());
                total += area;
            }
            return sum / total;
        }

        struct custom_scorer {
            template<typename T>
            static double score(array_view<const T>) {
                return 0;
            }
        };
    }

    TEST_CASE("partition row terms reproduce the dense scorers", "[assessment_partition]") {
        std::mt19937 gen(42);
        std::uniform_int_distribution<int> size_dist(1, 6);
        std::uniform_int_distribution<int> count_dist(0, 9);
        std::bernoulli_distribution zero_dist(0.4);
        for (int trial = 0; trial < 200; trial++) {
            const index_t num_rows = size_dist(gen);
            const index_t num_cols = size_dist(gen);
            const index_t zero_row = (trial % 2 == 0) ? (index_t) (gen() % num_rows) : invalid_index;
            array_2d<double> m = array_2d<double>::from_shape({(size_t) num_rows, (size_t) num_cols});
            double total = 0;
            for (index_t i = 0; i < num_rows; i++) {
                for (index_t j = 0; j < num_cols; j++) {
                    m(i, j) = (i == zero_row || zero_dist(gen)) ? 0 : count_dist(gen);
                    total += m(i, j);
                }
            }
            if (total == 0) {
                m(num_rows - 1, num_cols - 1) = 1;
            }
            REQUIRE(score_from_row_terms<scorer_partition_BCE>(m) == scorer_partition_BCE::score(m.view()));
            REQUIRE(score_from_row_terms<scorer_partition_DHamming>(m) ==
                    scorer_partition_DHamming::score(m.view()));
            REQUIRE(score_from_row_terms<scorer_partition_DCovering>(m) ==
                    scorer_partition_DCovering::score(m.view()));
        }
    }

    TEST_CASE("partition row terms special rows", "[assessment_partition]") {
        using partition_internal::bce_row_term;
        using partition_internal::dhamming_row_term;
        using partition_internal::dcovering_row_term;
        const double A[] = {2, 6, 4};

        // empty row
        std::vector<label_count> empty;
        REQUIRE(bce_row_term(empty.data(), empty.data(), 0, A) == 0);
        REQUIRE(dhamming_row_term(empty.data(), empty.data(), 0, A) == 0);
        REQUIRE(dcovering_row_term(empty.data(), empty.data(), 0, A) == 0);
        REQUIRE(row_term<scorer_partition_BCE>::term(empty.data(), empty.data(), 0, A) == 0);
        REQUIRE(row_term<scorer_partition_DHamming>::term(empty.data(), empty.data(), 0, A) == 0);
        REQUIRE(row_term<scorer_partition_DCovering>::term(empty.data(), empty.data(), 0, A) == 0);

        // single entry, part of a ground-truth region
        std::vector<label_count> single{{1, 3}};
        REQUIRE(bce_row_term(single.data(), single.data() + 1, 3, A) == 3.0 * 0.5);
        REQUIRE(dhamming_row_term(single.data(), single.data() + 1, 3, A) == 3);
        REQUIRE(dcovering_row_term(single.data(), single.data() + 1, 3, A) == 0.5 * 3);

        // single entry equal to its ground-truth region: the term is the area for every measure
        std::vector<label_count> whole{{2, 4}};
        REQUIRE(bce_row_term(whole.data(), whole.data() + 1, 4, A) == 4);
        REQUIRE(dhamming_row_term(whole.data(), whole.data() + 1, 4, A) == 4);
        REQUIRE(dcovering_row_term(whole.data(), whole.data() + 1, 4, A) == 4);

        // row equal to the column sums (the region covers every ground-truth region)
        std::vector<label_count> all{{0, 2}, {1, 6}, {2, 4}};
        REQUIRE(bce_row_term(all.data(), all.data() + 3, 12, A) == 2.0 * (2.0 / 12) + 6.0 * (6.0 / 12) + 4.0 * (4.0 / 12));
        REQUIRE(dhamming_row_term(all.data(), all.data() + 3, 12, A) == 6);
        REQUIRE(dcovering_row_term(all.data(), all.data() + 3, 12, A) == 6.0 / 12 * 12);

        // the largest count is not the first one
        std::vector<label_count> row{{0, 1}, {2, 3}};
        REQUIRE(dhamming_row_term(row.data(), row.data() + 2, 4, A) == 3);
        REQUIRE(dcovering_row_term(row.data(), row.data() + 2, 4, A) == 3.0 / 5 * 4);
    }

    TEST_CASE("partition scorers with row terms", "[assessment_partition]") {
        using partition_internal::has_row_term;
        static_assert(has_row_term<scorer_partition_BCE>, "");
        static_assert(has_row_term<scorer_partition_DHamming>, "");
        static_assert(has_row_term<scorer_partition_DCovering>, "");
        static_assert(has_row_term<const scorer_partition_BCE>, "");
        static_assert(has_row_term<const scorer_partition_DHamming &>, "");
        static_assert(has_row_term<scorer_partition_DCovering &&>, "");
        static_assert(has_row_term<const scorer_partition_DCovering &>, "");
        static_assert(!has_row_term<custom_scorer>, "");
        static_assert(!has_row_term<const custom_scorer &>, "");
        static_assert(!has_row_term<int>, "");
    }
}
