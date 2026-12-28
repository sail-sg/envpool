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

#include "envpool/vizdoom/vision/bindings.h"

#include <cmath>
#include <complex>
#include <memory>

#include "envpool/vizdoom/vision/scene.h"

namespace vizdoom::vision {
PYBIND11_MODULE(_navigation, m) {
  py::class_<Scene>(m, "Scene")
      .def(py::init([](const Array<std::uint8_t>& rgb, float yaw) {
             Check(rgb, {3, 1080, 1920});
             if (!std::isfinite(yaw)) {
               throw py::value_error("Invalid heading");
             }
             auto frame = std::make_unique<Scene>();
             frame->camera = {1920, 1080, 906, 720, 864, 959.5f, 452.5f};
             frame->Look(rgb.data(), 10, std::polar(1.f, yaw));
             return frame;
           }),
           py::arg("rgb").noconvert(), py::arg("prediction"))
      .def_property_readonly("yaw",
                             [](const Scene& s) { return std::arg(s.heading); })
      .def_readonly("confidence", &Scene::confidence)
      .def_property_readonly("ranges", [](const Scene& s) {
        Array<float> a({128, 3});
        auto out = a.mutable_unchecked<2>();
        for (int i = 0; i < 128; ++i) {
          out(i, 0) = s.rays[i].clear;
          out(i, 1) = s.rays[i].range;
          out(i, 2) = s.rays[i].wall;
        }
        return a;
      });
  BindLocalization(m);
  BindRoutes(m);
  BindFloors(m);
  BindRecognition(m);
}
}  // namespace vizdoom::vision
