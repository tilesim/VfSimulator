// Score one path per line, reusing the loaded VFSim parameters across candidates.
#if __has_include("native/api/input_api.h")
#include "native/api/input_api.h"
#include "native/core/execution/scoring_stream.h"
#include "native/core/simulator.h"
#else
#include "api/input_api.h"
#include "core/execution/scoring_stream.h"
#include "core/simulator.h"
#endif
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    vfsim::setScoringStreamEnabled(true);
    vfsim::CoreVfCostModel model(argv[1], {});
    for (std::string path; std::getline(std::cin, path);) {
        try {
            auto vf = std::filesystem::path(path).extension() == ".cce"
                ? vfsim::InputAPI::loadCce(path, argv[2]) : vfsim::InputAPI::loadJson(path);
            const auto result = model.runVfInfo(vf);
            std::cout << result.vfEndCycle << ' ' << result.linearInstCount << '\n';
        } catch (const std::exception &) {
            // Python retries this input with the diagnostic CLI.
            std::cout << "retry\n";
        }
    }
}
