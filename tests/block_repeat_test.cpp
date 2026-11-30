// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0
//
// Regression coverage for the compacted row representation (CanonicalLoop::
// blockRepeat): one row template repeated for independent top blocks must keep
// the per-row scheduling identity of the original flat top-level blocks, on both
// the eager preparation and the streamed scoring cursor.
#include "api/common/schema.h"
#include "api/input_api.h"
#include "core/execution/prepare.h"
#include "core/execution/scoring_stream.h"
#include "core/params/database.h"
#include "core/params/uarch.h"
#include "core/simulator.h"
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Counts {
  int64_t cycles = 0, vfEnd = 0, events = -1;
  std::string mode;
};

Counts run(const vfsim::CanonicalVfInfo &vf, bool stream) {
  vfsim::setScoringStreamEnabled(stream);
  const vfsim::CoreVfCostModel model({}, {}, false, false);
  const auto result = model.runVfInfo(vf, 0);
  return Counts{result.cyclesExecuted, result.vfEndCycle,
                result.scoringEventCount, result.scoringMode};
}

void checkPair(const std::filesystem::path &flat,
               const std::filesystem::path &compact, const std::string &name) {
  const auto flatVf = vfsim::InputAPI::loadJson(flat);
  const auto compactVf = vfsim::InputAPI::loadJson(compact);
  for (bool stream : {false, true}) {
    const Counts a = run(flatVf, stream);
    const Counts b = run(compactVf, stream);
    require(a.mode == b.mode,
            name + ": route mismatch " + a.mode + " vs " + b.mode);
    require(a.cycles == b.cycles,
            name + ": cycles " + std::to_string(a.cycles) + " vs " +
                std::to_string(b.cycles));
    require(a.vfEnd == b.vfEnd,
            name + ": vfEndCycle " + std::to_string(a.vfEnd) + " vs " +
                std::to_string(b.vfEnd));
    require(a.events == b.events,
            name + ": events " + std::to_string(a.events) + " vs " +
                std::to_string(b.events));
  }
}

std::vector<vfsim::CanonicalNode>
rowNodes(const vfsim::CanonicalVfInfo &flat, size_t wanted) {
  std::vector<vfsim::CanonicalNode> loops;
  for (const auto &node : flat.context) {
    if (loops.size() == wanted)
      break;
    if (std::holds_alternative<std::shared_ptr<const vfsim::CanonicalLoop>>(
            node.payload))
      loops.push_back(node);
  }
  return loops;
}

// Unsupported shapes must be refused instead of being scheduled with the wrong
// per-row block ids: a row template cannot be unrolled, and its row loop cannot
// itself be another block-repeat template.
void checkUnsupported(const std::filesystem::path &compact) {
  {
    auto vf = vfsim::InputAPI::loadJson(compact);
    for (auto &node : vf.context) {
      auto *loop = std::get_if<std::shared_ptr<const vfsim::CanonicalLoop>>(
          &node.payload);
      if (loop == nullptr || !*loop || !(*loop)->blockRepeat)
        continue;
      vfsim::CanonicalLoop copy = **loop;
      copy.unroll = int64_t{2};
      node = vfsim::CanonicalNode::makeLoop(std::move(copy));
    }
    bool refused = false;
    try {
      vfsim::setScoringStreamEnabled(false);
      const vfsim::CoreVfCostModel model({}, {}, false, false);
      (void)model.runVfInfo(vf, 0);
    } catch (const std::exception &error) {
      refused = std::string(error.what()).find("unroll 1") != std::string::npos;
    }
    require(refused, "block_repeat unroll must be rejected explicitly");
  }
  {
    auto vf = vfsim::InputAPI::loadJson(compact);
    for (auto &node : vf.context) {
      auto *loop = std::get_if<std::shared_ptr<const vfsim::CanonicalLoop>>(
          &node.payload);
      if (loop == nullptr || !*loop || !(*loop)->blockRepeat)
        continue;
      vfsim::CanonicalLoop copy = **loop;
      for (auto &child : copy.body) {
        auto *inner =
            std::get_if<std::shared_ptr<const vfsim::CanonicalLoop>>(
                &child.payload);
        if (inner == nullptr || !*inner)
          continue;
        vfsim::CanonicalLoop nested = **inner;
        nested.blockRepeat = true;
        nested.loopId = "nested.repeat";
        child = vfsim::CanonicalNode::makeLoop(std::move(nested));
      }
      node = vfsim::CanonicalNode::makeLoop(std::move(copy));
    }
    bool refused = false;
    try {
      vfsim::setScoringStreamEnabled(false);
      const vfsim::CoreVfCostModel model({}, {}, false, false);
      (void)model.runVfInfo(vf, 0);
    } catch (const std::exception &error) {
      refused = std::string(error.what()).find("nest") != std::string::npos;
    }
    require(refused, "nested block_repeat must be rejected explicitly");
  }
}

// A full repeat range followed by normal root loops must fail fast when the top
// block id would leave int32 instead of wrapping the key.
void checkIdRangeExhaustion(const std::filesystem::path &compact,
                            const std::filesystem::path &flat) {
  auto vf = vfsim::InputAPI::loadJson(compact);
  const auto flatVf = vfsim::InputAPI::loadJson(flat);
  for (auto &node : vf.context) {
    auto *loop = std::get_if<std::shared_ptr<const vfsim::CanonicalLoop>>(
        &node.payload);
    if (loop == nullptr || !*loop || !(*loop)->blockRepeat)
      continue;
    vfsim::CanonicalLoop copy = **loop;
    copy.count = int64_t{2147483647};
    node = vfsim::CanonicalNode::makeLoop(std::move(copy));
  }
  for (const auto &row : rowNodes(flatVf, 2))
    vf.context.push_back(row);
  bool refused = false;
  try {
    const vfsim::ParamDB db(VFSIM_SOURCE_ROOT);
    const auto cfg = vfsim::resolveUarch(db.uarch(), vf.uarch, false, false);
    (void)vfsim::prepareProgram(vf, db, cfg, false);
  } catch (const std::exception &error) {
    refused =
        std::string(error.what()).find("top block id range") != std::string::npos;
  }
  require(refused, "top block id range exhaustion must be explicit");
}
} // namespace

int main() {
  const std::filesystem::path dir = VFSIM_TEST_FIXTURE_DIR;
  checkPair(dir / "flat.json", dir / "compactA.json", "mixed-root");
  checkPair(dir / "flat.json", dir / "compactB.json", "chained-rows");
  checkUnsupported(dir / "compactA.json");
  checkIdRangeExhaustion(dir / "compactA.json", dir / "flat.json");
  return 0;
}
