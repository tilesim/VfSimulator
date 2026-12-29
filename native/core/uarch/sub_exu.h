#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vfsim {
struct SubEXU {
  int64_t readyCycle = -1000000000;
  using Overrides = std::unordered_map<std::string, int64_t>;
  struct Reservation {
    int64_t end;
    const Overrides *exceptions; // immutable ParamDB table, owned by the simulation
  };
  std::vector<Reservation> conditional;
  void start(int64_t cycle, int64_t interval, const Overrides &overrides) {
    if (std::any_of(overrides.begin(), overrides.end(),
                    [interval](const auto &pair) { return pair.second < interval; })) {
      conditional.erase(std::remove_if(conditional.begin(), conditional.end(),
          [cycle](const auto &r) { return r.end <= cycle; }), conditional.end());
      conditional.push_back({cycle + interval, &overrides});
    } else {
      readyCycle = std::max(readyCycle, cycle + interval);
    }
  }
  int64_t readyFor(const std::string &target) const {
    auto ready = readyCycle;
    for (const auto &r : conditional)
      if (!r.exceptions->count(target))
        ready = std::max(ready, r.end);
    return ready;
  }
};
} // namespace vfsim
