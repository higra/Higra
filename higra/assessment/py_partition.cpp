/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Contributor(s) : Benjamin Perret                                         *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

#include "py_partition.hpp"
#include "../py_common.hpp"
#include "higra/assessment/partition.hpp"
namespace py_partition {
    using namespace hg;
    namespace py = pybind11;

    void py_init_assessment_partition(pybind11::module &m) {

        py::enum_<partition_measure>(m, "PartitionMeasure",
                                     "Quality measures usable with partition assessment")
                .value("BCE", partition_measure::BCE)
                .value("DHamming", partition_measure::DHamming)
                .value("DCovering", partition_measure::DCovering);

        m.def("_assess_partition",
              [](hg::array_view<const index_t> candidate,
                 hg::array_view<const index_t> ground_truth,
                 partition_measure measure) {
                  switch (measure) {
                      case partition_measure::DHamming:
                          return assess_partition(candidate, ground_truth, scorer_partition_DHamming());
                      case partition_measure::DCovering:
                          return assess_partition(candidate, ground_truth, scorer_partition_DCovering());
                      case partition_measure::BCE:
                          return assess_partition(candidate, ground_truth, scorer_partition_BCE());
                      default:
                          throw std::runtime_error(
                                  "Partition measure is not known, see enumeration PartitionMeasure for legal values.");
                  }
              },
              "Assess a given candidate partition with a ground-truth segmentation and an evaluation measure "
              "(see enumeration PartitionMeasure). The candidate and ground-truth partitions must be given as "
              "labelisations with non-negative integer labels; the labels do not need to be contiguous.",
              py::arg("candidate"),
              py::arg("ground_truth"),
              py::arg("partition_measure"));
    }
}
