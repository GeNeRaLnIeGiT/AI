
#include <vector>
#include <string>
#include <cmath>
#include <iostream>
#include "common.h" // Include the shared header

// CUDA error checking macro, defined on a single logical line for C++
#define CUDA_CHECK(call) do { cudaError_t err = call; if (err != cudaSuccess) { fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)

// Host function to calculate Haversine distance on CPU
// deg2rad is now in common.h
__host__ double calculateDistanceCPU(const GpuCity& c1, const GpuCity& c2) {
    double lat1 = deg2rad(c1.y), lon1 = deg2rad(c1.x);
    double lat2 = deg2rad(c2.y), lon2 = deg2rad(c2.x);
    double a = sin((lat2-lat1)/2)*sin((lat2-lat1)/2) + cos(lat1)*cos(lat2)*sin((lon2-lon1)/2)*sin((lon2-lon1)/2);
    return 6371.0 * 2.0 * atan2(sqrt(a), sqrt(1-a));
}

// CUDA kernel for parallel distance calculation
__global__ void calculateDistanceKernel(GpuCity* d_cities, double* d_distMatrix, int numCities) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < numCities) {
        // Each thread calculates an entire row of the distance matrix
        for (int j = 0; j < numCities; ++j) {
            if (i == j) {
                d_distMatrix[i * numCities + j] = 0.0;
            } else {
                double lat1 = deg2rad(d_cities[i].y), lon1 = deg2rad(d_cities[i].x);
                double lat2 = deg2rad(d_cities[j].y), lon2 = deg2rad(d_cities[j].x);
                double a = sin((lat2 - lat1) / 2) * sin((lat2 - lat1) / 2) + 
                           cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) * sin((lon2 - lon1) / 2);
                d_distMatrix[i * numCities + j] = 6371.0 * 2.0 * atan2(sqrt(a), sqrt(1 - a));
            }
        }
    }
}

// Host function to manage GPU memory and kernel launch for distance matrix calculation
extern "C" void calculateDistanceMatrixGPU(const std::vector<City>& allCities, std::vector<std::vector<double>>& distMatrix) {
    int numCities = allCities.size();

    // 1. Prepare data for GPU
    std::vector<GpuCity> h_cities(numCities);
    for (int i = 0; i < numCities; ++i) {
        h_cities[i].x = allCities[i].x;
        h_cities[i].y = allCities[i].y;
    }

    // Allocate memory on GPU
    GpuCity* d_cities;
    double* d_distMatrix;

    CUDA_CHECK(cudaMalloc((void**)&d_cities, numCities * sizeof(GpuCity)));
    CUDA_CHECK(cudaMalloc((void**)&d_distMatrix, numCities * numCities * sizeof(double)));

    // Copy city data from host to device
    CUDA_CHECK(cudaMemcpy(d_cities, h_cities.data(), numCities * sizeof(GpuCity), cudaMemcpyHostToDevice));

    // Launch kernel
    int blockSize = 256;
    int gridSize = (numCities + blockSize - 1) / blockSize;

    calculateDistanceKernel<<<gridSize, blockSize>>>(d_cities, d_distMatrix, numCities);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // Wait for kernel to finish

    // Copy distance matrix from device to host
    std::vector<double> h_distMatrix_flat(numCities * numCities);
    CUDA_CHECK(cudaMemcpy(h_distMatrix_flat.data(), d_distMatrix, numCities * numCities * sizeof(double), cudaMemcpyDeviceToHost));

    // Populate the 2D distMatrix vector
    for (int i = 0; i < numCities; ++i) {
        for (int j = 0; j < numCities; ++j) {
            distMatrix[i][j] = h_distMatrix_flat[i * numCities + j];
        }
    }

    // Free GPU memory
    CUDA_CHECK(cudaFree(d_cities));
    CUDA_CHECK(cudaFree(d_distMatrix));
}

