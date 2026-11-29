/***************************************************************************
* Copyright ESIEE Paris (2018)                                             *
*                                                                          *
* Contributor(s) : Benjamin Perret                                         *
*                                                                          *
* Distributed under the terms of the CECILL-B License.                     *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/

#include "py_contour_2d.hpp"

#include "../py_common.hpp"
#include "higra/image/contour_2d.hpp"
namespace py_contour_2d {

    using namespace hg;
    namespace py = pybind11;

    // Python-style index: negative values count from the end; out of range raises IndexError.
    template<typename size_type>
    index_t sequence_index(index_t i, size_type size) {
        const auto n = static_cast<index_t>(size);
        if (i < 0) {
            i += n;
        }
        if (i < 0 || i >= n) {
            throw py::index_error("index out of range");
        }
        return i;
    }

    void py_init_contour_segment_2d(pybind11::module &m) {

        using class_t = contour_segment_2d;
        auto c = py::class_<class_t>(m, "ContourSegment2d",
                                     "A contour segment is an ordered list of contour elements that "
                                     "are considered to form a straight line segment."
                                     "A contour element is a pair (edge_index, coordinates) where coordinates is a 2d point.");
        c.def("__iter__", [](class_t &c) {

                  auto transform = [](const std::pair<index_t, point_2d_f> &e) {
                      return std::make_pair(e.first, std::make_pair(e.second[0], e.second[1]));
                  };
                  // ::TODO:: remove this transform iterator when points can be converted to Python directly
                  using transform_it_t = transform_forward_iterator<
                          decltype(transform),
                          contour_2d_internal::contour_segment_2d_iterator<point_2d_f>,
                          std::pair<index_t, std::pair<double, double> > >;
                  return py::make_iterator(transform_it_t(c.begin(), transform), transform_it_t(c.end(), transform));
                  //return py::make_iterator(c.begin(), c.end());
              },
              "Iterator on the contour elements of the contour segment. ",
              py::keep_alive<0, 1>());
        c.def("__len__", &class_t::size, "Number of elements in the contour segment.");
        c.def("__getitem__", [](class_t &c, index_t i) {
                  // ::TODO:: return the element directly when points can be converted to Python
                  const auto &e = c[sequence_index(i, c.size())];
                  return std::make_pair(e.first, std::make_pair(e.second[0], e.second[1]));
              },
              "Contour element at the given index. Negative indices count from the end.",
              py::arg("index"));
        // ::TODO:: uncomment when points can be converted to Python
        //c.def("first", &class_t::first, "First element of the contour segment.");
        //c.def("last", &class_t::last, "First element of the contour segment.");
        c.def("norm", &class_t::norm, "Distance between first and last elements of the contour segment.");
        c.def("angle", &class_t::angle, "Angle of the vector (last()-first()) in [-pi; pi].");
        c.def("distance_to_point", [](class_t &c, hg::array_view<const double> point) {
                  if (point.dimension() != 1 || point.size() != 2) {
                      throw py::type_error("distance_to_point(): the argument 'point' must be a 1d array of 2 values.");
                  }
                  return c.distance_to_point(point_2d_f{{point(0), point(1)}});
              },
              "Distance between the given point and the line "
              "defined by the fist and last element of the contour segment.",
              py::arg("point"));
    }

    void py_init_polyline_contour_2d(pybind11::module &m) {

        using class_t = polyline_contour_2d;
        auto c = py::class_<class_t>(m, "PolylineContour2d",
                                     "A polyline contour is an ordered list of contour segment "
                                     "that form a continuous piece of frontier between 2 regions.\n"
                                     "Note that consecutive segments share their extremities: given two consecutive "
                                     "contour segments s1 and s2, "
                                     "the last element of s1 is equal to the first element of s2.");
        c.def("__iter__", [](py::object self) {
                  // segments refer to the polyline: obtain them through __getitem__, which keeps it alive
                  const auto size = static_cast<index_t>(self.cast<const class_t &>().size());
                  py::list segments;
                  for (index_t i = 0; i < size; i++) {
                      segments.append(self.attr("__getitem__")(i));
                  }
                  return py::iter(segments);
              },
              "Iterator on the contour segments of the polyline contour. ");
        c.def("__len__", &class_t::size, "Number of segments in the polyline contour.");
        c.def("__getitem__", [](class_t &c, index_t i) { return c[sequence_index(i, c.size())]; },
              "Contour segment at the given index. Negative indices count from the end.",
              py::keep_alive<0, 1>(),
              py::arg("index"));
        c.def("subdivide", &class_t::subdivide,
              "Subdivide the line such that the distance between the line\n"
              "joining the extremities of the contour segment and each of its elements is lower than the threshold (\n"
              "Ramer–Douglas–Peucker algorithm) or smaller than the minimal specified size\n"
              "\n"
              "The threshold is equal to\n"
              "- epsilon if relative_epsilon is false\n"
              "- epsilon times the distance between the segment extremities if relative_epsilon is true\n",
              py::arg("epsilon") = 0.1,
              py::arg("relative_epsilon") = true,
              py::arg("min_size") = 2
        );
    }

    void py_init_contour_2d_impl(pybind11::module &m) {

        using class_t = contour_2d;
        auto c = py::class_<class_t>(m, "Contour2d", "A contour2d is a set of polyline contours. "
                                                     "Each polyline contour represent a continuous piece of contour between two regions.");
        c.def("__iter__", [](class_t &c) {
                  return py::make_iterator(c.begin(), c.end());
              },
              "Iterator on the polyline contours. ",
              py::keep_alive<0, 1>());
        c.def("__len__", &class_t::size, "Number of polyline contours.");
        c.def("__getitem__", [](class_t &c, index_t i) -> polyline_contour_2d & {
                  return c[sequence_index(i, c.size())];
              },
              "Polyline contour at the given index. Negative indices count from the end.\n\n"
              "The returned polyline contour is part of the contour, not a copy: modifying it, "
              "for example with ``subdivide``, modifies the contour.",
              py::return_value_policy::reference_internal,
              py::arg("index"));
        c.def("subdivide", &class_t::subdivide,
              "Subdivide each segment of the contour such that: "
              "For each segment, the distance between the line joining the extremities "
              "of the segment and each of its elements is lower than the given threshold ("
              "Ramer–Douglas–Peucker algorithm) or smaller than the minimal specified size"
              "\n"
              "The threshold is equal to\n"
              "- epsilon if relative_epsilon is false\n"
              "- epsilon times the distance between the segment extremities if relative_epsilon is true\n"
              "\n"
              "Implementation note: simply call subdivide on each polyline of the contour.",
              py::arg("epsilon") = 0.1,
              py::arg("relative_epsilon") = true,
              py::arg("min_size") = 2
        );
    }


    struct def_fit_contour_2d {
        template<typename T>
        static
        void def(pybind11::module &m, const char *doc) {
            m.def("fit_contour_2d", [](const hg::ugraph &graph,
                                       const std::vector<size_t> &shape,
                                       const hg::array_view<const T> &weights) {
                      hg::embedding_grid_2d embedding(shape);
                      return hg::fit_contour_2d(graph, embedding, weights);
                  },
                  doc,
                  py::arg("graph"),
                  py::arg("shape"),
                  py::arg("edgeWeights"));
        }
    };

    void py_init_contour_2d(pybind11::module &m) {
        py_init_contour_segment_2d(m);
        py_init_polyline_contour_2d(m);
        py_init_contour_2d_impl(m);

        add_type_overloads<def_fit_contour_2d, HG_TEMPLATE_NUMERIC_TYPES>
                (m,
                 "Construct a contour_2d object from a graph cut of a 2d image with a 4 adjacency (non zero edges are part of the cut).");

        m.def("_rag_2d_vertex_perimeter_and_edge_length",
              [](const ugraph &rag,
                 const hg::array_view<const index_t> &vertex_map,
                 const hg::array_view<const index_t> &edge_map,
                 const std::vector<size_t> &shape,
                 const ugraph &graph,
                 double epsilon = 0.1,
                 bool relative_epsilon = true,
                 int min_size = 2) {
                  hg::embedding_grid_2d embedding(shape);
                  auto res = rag_2d_vertex_perimeter_and_edge_length(
                          rag,
                          vertex_map,
                          edge_map,
                          embedding,
                          graph,
                          epsilon,
                          relative_epsilon,
                          min_size
                  );
                  return pybind11::make_tuple(std::move(res.first), std::move(res.second));
              },
              "",
              py::arg("rag"),
              py::arg("vertex_map"),
              py::arg("edge_map"),
              py::arg("shape"),
              py::arg("graph"),
              py::arg("epsilon") = 0.1,
              py::arg("relative_epsilon") = true,
              py::arg("min_size") = 2
        );
    }
}
