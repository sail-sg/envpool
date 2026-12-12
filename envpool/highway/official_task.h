// Copyright 2026 Garena Online Private Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef ENVPOOL_HIGHWAY_OFFICIAL_TASK_H_
#define ENVPOOL_HIGHWAY_OFFICIAL_TASK_H_

#include <random>
#include <string>

#include "envpool/highway/official_scene.h"

namespace highway::official {

[[nodiscard]] Road MakeMergeRoad();
[[nodiscard]] int ResetMergeVehicles(Road* road, double position_noise0,
                                     double position_noise1,
                                     double position_noise2,
                                     double speed_noise0, double speed_noise1,
                                     double speed_noise2);
[[nodiscard]] Road MakeMergeGenericRoad(int lanes, double before_merge,
                                        double converge_merge,
                                        double parallel_merge,
                                        double after_merge);
[[nodiscard]] int ResetMergeGenericVehicles(Road* road, int lanes,
                                            int vehicle_count,
                                            double max_position,
                                            std::mt19937* generator);
[[nodiscard]] Road MakeRoundaboutRoad();
[[nodiscard]] int ResetRoundaboutVehicles(Road* road, std::mt19937* generator);
[[nodiscard]] Road MakeRoundaboutGenericRoad(double radius, int lanes);
[[nodiscard]] int ResetRoundaboutGenericVehicles(Road* road, int vehicle_count,
                                                 std::mt19937* generator);
[[nodiscard]] Road MakeTwoWayRoad();
[[nodiscard]] int ResetTwoWayVehicles(Road* road, std::mt19937* generator);
[[nodiscard]] Road MakeUTurnRoad();
[[nodiscard]] int ResetUTurnVehicles(Road* road, std::mt19937* generator);
[[nodiscard]] Road MakeParkingRoad();
[[nodiscard]] Road MakeRandomRoad(std::mt19937* generator, int parking_seed);
[[nodiscard]] int ResetParkingVehicles(Road* road, double ego_x,
                                       double ego_heading, int goal_spot,
                                       bool add_parked_vehicles);
[[nodiscard]] Road MakeExitRoad();
[[nodiscard]] int ResetExitVehicles(Road* road, std::mt19937* generator);
[[nodiscard]] Road MakeIntersectionRoad();
void UpdateIntersectionTraffic(Road* road, std::mt19937* generator, int players,
                               double spawn_probability);
[[nodiscard]] int ResetIntersectionVehicles(Road* road, std::mt19937* generator,
                                            int players,
                                            int simulation_frequency);
[[nodiscard]] Road MakeLaneKeepingRoad();
[[nodiscard]] int ResetLaneKeepingVehicle(Road* road);
[[nodiscard]] Road MakeRacetrackRoad(const std::string& scenario);
[[nodiscard]] int ResetRacetrackVehicles(Road* road, std::mt19937* generator);

}  // namespace highway::official

#endif  // ENVPOOL_HIGHWAY_OFFICIAL_TASK_H_
