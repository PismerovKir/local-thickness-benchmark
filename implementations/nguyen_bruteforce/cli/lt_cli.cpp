// CLI wrapper around the Nguyen et al. (2022) brute-force reference implementation.
// The original sources in ../code are used unchanged; only I/O and timing are added here.
//
// Usage: lt_cli <in.raw uint8, z-y-x C-order> <dimZ> <dimY> <dimX> <out.raw float32>
// Output: local thickness (DIAMETER, voxels), same layout as the input.
#include "../code/LocalThicknessMap/Cube.h"
#include "../code/LocalThicknessMap/DistanceMap.h"
#include "../code/LocalThicknessMap/LocalThicknessMap.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
	if (argc != 6) {
		std::cerr << "usage: lt_cli in.raw dimZ dimY dimX out.raw\n";
		return 1;
	}
	int dz = std::stoi(argv[2]), dy = std::stoi(argv[3]), dx = std::stoi(argv[4]);
	Cube<char> mask(dx, dy, dz);
	std::ifstream in(argv[1], std::ios::binary);
	in.read(reinterpret_cast<char*>(mask.Pointer()), mask.data.size());
	if (!in) { std::cerr << "read failed\n"; return 1; }
	for (auto& v : mask.data) v = v ? 1 : 0;

	auto t0 = std::chrono::steady_clock::now();
	Cube<float> dm = DistanceMapBruteForce(mask);
	auto t1 = std::chrono::steady_clock::now();
	Cube<float> ltm = LocalThicknessMapBruteForce(dm);
	auto t2 = std::chrono::steady_clock::now();

	std::ofstream out(argv[5], std::ios::binary);
	out.write(reinterpret_cast<const char*>(ltm.Pointer()), ltm.data.size() * sizeof(float));
	std::chrono::duration<double> a = t1 - t0, b = t2 - t1;
	std::cout << "\nTIME_DM " << a.count() << "\nTIME_LT " << b.count() << std::endl;
	return 0;
}
