/*
 * Copyright 2026 Garena Online Private Limited
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Numeric image-processing kernels for the heuristic. This module has no
// game, map, file or clock API.
#ifndef ENVPOOL_VIZDOOM_VISION_BINDINGS_H_
#define ENVPOOL_VIZDOOM_VISION_BINDINGS_H_
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <initializer_list>

namespace vizdoom::vision {
namespace py = pybind11;
template <class T>
using Array = py::array_t<T, py::array::c_style>;
inline void Check(const py::array& a, std::initializer_list<int> shape) {
  int axis = 0;
  for (int length : shape) {
    if (axis >= a.ndim() || (length >= 0 && a.shape(axis) != length)) {
      throw py::value_error("Unexpected image dimensions");
    }
    ++axis;
  }
  if (a.ndim() != axis) {
    throw py::value_error("Unexpected number of image axes");
  }
}
void BindFloors(py::module_&);
void BindRecognition(py::module_&);
void BindLocalization(py::module_&);
void BindRoutes(py::module_&);
}  // namespace vizdoom::vision
#endif  // ENVPOOL_VIZDOOM_VISION_BINDINGS_H_
