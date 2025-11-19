
#pragma once

#include <string>
#include <vector>
#include <cmath> // For M_PI, sin, cos, atan2

// Original City structure from main.cpp
struct City {
    int id;
    std::string name;
    double x, y;
};

// Structure for a City, suitable for GPU (no id or name needed on GPU)
struct GpuCity {
    double x, y;
};

// Function to convert degrees to radians, now shared and conditionally compiled
#ifdef __CUDACC__
__host__ __device__
#endif
inline double deg2rad(double deg) { return deg * M_PI / 180.0; }
