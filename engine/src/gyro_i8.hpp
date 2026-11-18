#pragma once
// Gyro-S decode experts on Strata p100k's int8 grouped kernels (gyro_i8.cu).
#include "kernels.hpp"

namespace fnx {
struct GyroI8;
bool gyro_i8_on();
// card: 0 or 1; d_signs: the card's device copy of the 640 down-input Hadamard signs
GyroI8* gyro_i8_make(int card, const float* d_signs);
// the layer's routed experts for T rows: mixed (T x N floats, unrotated), jobs from the router; writes part[pair] rows
void gyro_i8_moe(GyroI8* g, const float* mixed, int T, const float* gu_signs, const Job* jobs, const int* njobs,
                 const char* const* ep_gu, float* part, void* st);
}  // namespace fnx
