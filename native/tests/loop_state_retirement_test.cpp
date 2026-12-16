// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/api/input_api.h"
#include "native/core/execution/loop_control.h"
#include "native/core/params/uarch.h"
#include "native/tests/deep_stream_models.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
using namespace vfsim;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

size_t compareControllers(const CanonicalVfInfo &vf, int64_t pause) {
  ParamDB db(VFSIM_SOURCE_ROOT);
  const auto cfg = resolveUarch(db.uarch(), vf.uarch, false, false);
  const auto program = prepareProgram(vf, db, cfg, false);
  LoopControl reference(cfg, program), reclaimed(cfg, program);
  reclaimed.setTraceRecordsEnabled(false);
  size_t peak = reclaimed.retainedStateCount();
  int64_t cycle = 0;
  for (const auto &inst : program.instructions) {
    if (inst.type == "membar")
      continue;
    cycle += pause;
    // Check forward progress per instruction. A complete multi-row run
    // can exceed a million cycles even when every dispatch progresses.
    const int64_t firstAttempt = cycle;
    while (true) {
      const bool expected = reference.canDispatch(inst, cycle);
      require(reclaimed.canDispatch(inst, cycle) == expected,
              "retirement changed dispatch readiness at sequence " +
                  std::to_string(inst.streamSeq));
      peak = std::max(peak, reclaimed.retainedStateCount());
      if (expected)
        break;
      require(++cycle - firstAttempt < 1000000, "controller did not make forward progress");
    }
    reference.notifyDispatch(inst, cycle);
    reclaimed.notifyDispatch(inst, cycle);
    peak = std::max(peak, reclaimed.retainedStateCount());
    ++cycle;
  }
  // The final block may remain until Engine destruction. Its state, unlike
  // historical rows, must not increase this peak as repeat counts grow.
  require(reclaimed.trace().empty(), "scoring must not collect loop traces");
  if (!program.instructions.empty()) {
    require(reference.retainedStateCount() > 0,
            "diagnostic controller must retain historical scheduling state");
    require(!reference.trace().empty(), "diagnostic trace was lost");
  }
  return peak;
}

CanonicalVfInfo repeatRows(const CanonicalVfInfo &input, int64_t rows) {
  auto vf = input;
  for (auto &node : vf.context) {
    const auto *loop =
        std::get_if<std::shared_ptr<const CanonicalLoop>>(&node.payload);
    if (loop != nullptr && *loop && (*loop)->blockRepeat) {
      auto copy = **loop;
      copy.count = rows;
      node = CanonicalNode::makeLoop(std::move(copy));
    }
  }
  return InputAPI::fromCanonical(vf);
}

void checkRepeatedBlocks(const std::filesystem::path &fixture) {
  const auto input = InputAPI::loadJson(fixture);
  for (int64_t pause : {0, 3}) {
    const auto peak = compareControllers(repeatRows(input, 64), pause);
    for (int64_t rows : {512, 2048})
      require(compareControllers(repeatRows(input, rows), pause) == peak,
              "runtime scheduling state grew with repeated row count");
  }
}
} // namespace

int main() {
  try {
    const auto root = std::filesystem::path(VFSIM_SOURCE_ROOT);
    checkRepeatedBlocks(root / "VFtest/canonical/fixtures/block_repeat/compactA.json");
    checkRepeatedBlocks(root / "VFtest/canonical/fixtures/block_repeat/compactB.json");
    for (const auto &path : {
             "VFtest/canonical/fixtures/v1_valid_top_blocks.json",
             "VFtest/canonical/fixtures/v1_valid_empty_top_block.json",
             "VFtest/canonical/fixtures/v1_valid_loop_carried.json",
             "VFtest/canonical/fixtures/block_repeat/flat.json"})
      compareControllers(InputAPI::loadJson(root / path), 2);
    compareControllers(InputAPI::fromCanonical(
        deep_test::flatDeep("nested-retirement", {2, 3, 4}, true)), 0);
    compareControllers(InputAPI::fromCanonical(
        deep_test::carriedDeep("deep-retirement", {2, 2, 2, 2, 2})), 1);
    std::cout << "loop-state retirement and readiness equivalence passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
