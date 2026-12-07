// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/core/execution/loop_control.h"
#include <algorithm>
#include <sstream>
#include <cstdlib>
#include <cstdio>
#include <cstdlib>
#include <cstdio>
namespace vfsim {
namespace {
std::string joinInts(const std::vector<int64_t> &values) {
  std::ostringstream out;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i)
      out << ',';
    out << values[i];
  }
  return out.str();
}
} // namespace
LoopControl::LoopControl(const UarchConfig &cfg, const PreparedProgram &p)
    : cfg_(cfg), vloopToDispatchDelay_(cfg.vloopToDispatchDelay),
      initialTopBlockVloopStartCycle_(cfg.initialTopBlockVloopStartCycle),
      nestedVloopInitialStartGap_(cfg.nestedVloopInitialStartGap),
      loop1MinFeedbackGap_(cfg.loop1MinFeedbackGap),
      innermostIterDispatchStride_(cfg.innermostIterDispatchStride),
      totalTopBlocks_(p.totalTopBlocks),
      topBlockLoopBounds_(p.topBlockLoopBounds),
      repeatTopBlocks_(p.repeatTopBlocks),
      emptyTopBlocks_(p.emptyTopBlocks) {
  initVloopStarts();
}
void LoopControl::setTopBlockVloop(int64_t topBlockId, int64_t startCycle) {
  if (topBlockVloopStart_.count(topBlockId))
    return;
  topBlockVloopStart_[topBlockId] = startCycle;
  topBlockBodyOpenTime_[topBlockId] = startCycle + vloopToDispatchDelay_;
}

const PreparedRepeatBlocks *
LoopControl::repeatRangeAt(int64_t topBlockId) const {
  auto it = repeatTopBlocks_.upper_bound(static_cast<int>(topBlockId));
  if (it == repeatTopBlocks_.begin())
    return nullptr;
  --it;
  if (topBlockId < static_cast<int64_t>(it->first) ||
      topBlockId >= static_cast<int64_t>(it->first) + it->second.count)
    return nullptr;
  return &it->second;
}

const std::vector<int64_t> &LoopControl::boundsFor(int64_t topBlockId) const {
  if (const PreparedRepeatBlocks *range = repeatRangeAt(topBlockId))
    return range->bounds;
  const auto it = topBlockLoopBounds_.find(static_cast<int>(topBlockId));
  static const std::vector<int64_t> kEmpty;
  return it == topBlockLoopBounds_.end() ? kEmpty : it->second;
}

void LoopControl::initTopBlockNestedStarts(int64_t topBlockId,
                                           int64_t topVloopStart) {
  const std::vector<int64_t> &bounds = boundsFor(topBlockId);
  if (bounds.empty())
    return;

  setTopBlockVloop(topBlockId, topVloopStart);
  // Depth 1..3 reproduce the historical wiring exactly (loop0 at the top block
  // start, loop1/loop2 one initial start gap apart). Deeper levels use the same
  // rule instead of never being opened, which used to leave every instruction of
  // a >=4-deep nest blocked forever in canDispatch.
  openNestedChain(topBlockId, {}, topVloopStart, 0, bounds);
}

// Opens the block of nesting `level` identified by `iters` (one iteration
// number per enclosing level, outermost first) and then the first block of
// every deeper level, each one nested_vloop_initial_start_gap after its parent.
// A level is only entered when the loop owning the enclosing block has
// iterations, matching the Expander, which never expands a zero-trip body.
void LoopControl::openNestedChain(int64_t topBlockId,
                                  std::vector<int64_t> iters,
                                  int64_t startCycle, int64_t level,
                                  const std::vector<int64_t> &bounds) {
  const std::string loopId = "loop" + std::to_string(level);
  const SchedulingKey key = makeKey(topBlockId, loopId, iters);
  vloopStart_[key] = startCycle;
  bodyOpenTime_[key] = startCycle + vloopToDispatchDelay_;
  if (traceRecordsEnabled_)
    pushTrace({topBlockId, loopId, iters, startCycle});

  if (level + 1 >= static_cast<int64_t>(bounds.size()))
    return;
  if (bounds[static_cast<size_t>(level)] <= 0)
    return;
  iters.push_back(0);
  openNestedChain(topBlockId, std::move(iters),
                  startCycle + nestedVloopInitialStartGap_, level + 1, bounds);
}




// Exact key retirement. blockEndLevels lists the closing depth indices, and
// schedulingKeys holds the identity of each level of this event, so the closed
// key is removed by identity rather than reconstructed from iteration numbers.
void LoopControl::retireClosedKeys(const DynamicInst &inst) {
  if (inst.topBlockId > activeTopBlock_) {
    // Canonical blocks reach IDU in nondecreasing order. Entering a newer block
    // proves the older blocks are dead, including blocks whose final preheader
    // has no loop key. Do not retire the current block from an early end marker.
    activeTopBlock_ = inst.topBlockId;
    const auto eraseOlder = [block = activeTopBlock_](auto &states, auto blockOf) {
      for (auto it = states.begin(); it != states.end();) {
        if (blockOf(it->first) < block)
          it = states.erase(it);
        else
          ++it;
      }
    };
    const auto topId = [](int64_t id) { return id; };
    const auto keyId = [](const SchedulingKey &key) { return key.topBlockId; };
    eraseOlder(topBlockVloopStart_, topId);
    eraseOlder(topBlockBodyOpenTime_, topId);
    eraseOlder(vloopStart_, keyId);
    eraseOlder(bodyOpenTime_, keyId);
    eraseOlder(lastDispatchTime_, keyId);
    eraseOlder(blockBaseCycle_, keyId);
  }
  const size_t levels = inst.schedulingKeys.size();
  for (const int64_t level : inst.blockEndLevels) {
    if (level < 0 || static_cast<size_t>(level) >= levels)
      continue;
    // Level 0 closes with the top block itself; leave it while instructions of
    // the same block can still follow this one.
    if (level == 0 && !inst.isLastInTopBlock)
      continue;
    const SchedulingKey &key = inst.schedulingKeys[static_cast<size_t>(level)];
    vloopStart_.erase(key);
    bodyOpenTime_.erase(key);
    lastDispatchTime_.erase(key);
    blockBaseCycle_.erase(key);
  }
}

void LoopControl::initVloopStarts() {
  if (totalTopBlocks_ <= 0)
    return;
  const auto firstTop = nextNonemptyTopBlock(0);
  if (!firstTop)
    return;
  setTopBlockVloop(*firstTop, initialTopBlockVloopStartCycle_);
  initTopBlockNestedStarts(*firstTop, initialTopBlockVloopStartCycle_);
}

std::optional<int64_t> LoopControl::nextNonemptyTopBlock(int64_t start) const {
  int64_t topBlockId = std::max<int64_t>(0, start);
  while (topBlockId < totalTopBlocks_) {
    if (const PreparedRepeatBlocks *range = repeatRangeAt(topBlockId)) {
      if (!range->empty)
        return topBlockId;
      // Jump past the whole registered range instead of guessing from start.
      auto next = repeatTopBlocks_.upper_bound(static_cast<int>(topBlockId));
      if (next == repeatTopBlocks_.begin())
        return std::nullopt;
      --next;
      topBlockId = static_cast<int64_t>(next->first) +
                   static_cast<int64_t>(next->second.count);
      continue;
    }
    if (!emptyTopBlocks_.count(topBlockId))
      return topBlockId;
    ++topBlockId;
  }
  return std::nullopt;
}

SchedulingKey LoopControl::makeKey(int64_t topBlockId, const std::string &loopId,
                                 const std::vector<int64_t> &iters) const {
  SchedulingKey key;
  key.topBlockId = topBlockId;
  // Only the canonical spellings are typed; everything else keeps the exact
  // historical text identity (loop00/loop01 etc. must not alias).
  const bool canonical = (loopId == "loop0" && iters.empty()) ||
                         (loopId == "loop1" && iters.size() == 1) ||
                         (loopId == "loop2" && iters.size() == 2);
  if (canonical) {
    key.depth = static_cast<int32_t>(iters.size());
    key.c0 = iters.empty() ? -1 : iters[0];
    key.c1 = iters.size() > 1 ? iters[1] : -1;
    return key;
  }
  key.slow = std::to_string(topBlockId) + "|" + loopId + "|" + joinInts(iters);
  return key;
}

SchedulingKey LoopControl::keyFromNormalized(const std::string &text) const {
  // Legacy normalised text is "<top>|loop<N>|<i,j>". Only the canonical shapes
  // are typed, and only when regenerating the canonical text reproduces the
  // input byte for byte; anything else keeps the exact historical string
  // identity. This rejects "01|loop1|02", "1|loop0|", trailing garbage and
  // numeric overflow instead of aliasing them.
  SchedulingKey key;
  key.slow = text;
  const size_t first = text.find('|');
  if (first == std::string::npos || first == 0)
    return key;
  const size_t second = text.find('|', first + 1);
  if (second == std::string::npos)
    return key;
  const auto parseNumber = [](const std::string &piece, int64_t *out) {
    if (piece.empty())
      return false;
    size_t i = 0;
    bool negative = false;
    if (piece[0] == '-') {
      negative = true;
      i = 1;
      if (piece.size() == 1)
        return false;
    }
    int64_t value = 0;
    for (; i < piece.size(); ++i) {
      const char c = piece[i];
      if (c < '0' || c > '9')
        return false;
      if (value > (std::numeric_limits<int64_t>::max() - (c - '0')) / 10)
        return false;
      value = value * 10 + (c - '0');
    }
    *out = negative ? -value : value;
    return true;
  };
  int64_t top = 0;
  if (!parseNumber(text.substr(0, first), &top) || top < 0)
    return key;
  const std::string loopId = text.substr(first + 1, second - first - 1);
  std::vector<int64_t> iters;
  const std::string coords = text.substr(second + 1);
  if (!coords.empty()) {
    size_t pos = 0;
    while (true) {
      const size_t comma = coords.find(',', pos);
      const std::string piece =
          comma == std::string::npos ? coords.substr(pos)
                                     : coords.substr(pos, comma - pos);
      int64_t value = 0;
      if (!parseNumber(piece, &value))
        return key;
      iters.push_back(value);
      if (comma == std::string::npos)
        break;
      pos = comma + 1;
    }
  }
  const bool canonical = (loopId == "loop0" && iters.empty()) ||
                         (loopId == "loop1" && iters.size() == 1) ||
                         (loopId == "loop2" && iters.size() == 2);
  if (!canonical)
    return key;
  const std::string regenerated =
      std::to_string(top) + "|" + loopId + "|" + joinInts(iters);
  if (regenerated != text)
    return key;
  SchedulingKey typed;
  typed.topBlockId = top;
  typed.depth = static_cast<int32_t>(iters.size());
  typed.c0 = iters.empty() ? -1 : iters[0];
  typed.c1 = iters.size() > 1 ? iters[1] : -1;
  return typed;
}

std::optional<SchedulingKey> LoopControl::normalizeBlockKey(
    const std::pair<std::string, std::vector<int64_t>> &raw,
    int64_t topBlockId) const {
  if (raw.first.empty())
    return std::nullopt;
  return makeKey(topBlockId, raw.first, raw.second);
}

std::optional<SchedulingKey>
LoopControl::currentInnerBlockKey(const DynamicInst &inst) const {
  const int64_t topBlockId = inst.topBlockId;
  if (!inst.schedulingKeys.empty())
    return inst.schedulingKeys.back();
  if (!inst.normalizedBlockKeys.empty())
    return keyFromNormalized(inst.normalizedBlockKeys.back());
  const auto &bk = inst.blockKeyByLevel;
  if (!bk.empty()) {
    return normalizeBlockKey(bk.back(), topBlockId);
  }
  return std::nullopt;
}

void LoopControl::updateLastDispatch(const DynamicInst &inst, int64_t cycle) {
  const int64_t topBlockId = inst.topBlockId;
  const auto &bk = inst.blockKeyByLevel;
  if (!inst.schedulingKeys.empty()) {
    for (const auto &key : inst.schedulingKeys)
      lastDispatchTime_[key] = cycle;
    return;
  }
  if (!inst.normalizedBlockKeys.empty()) {
    for (const auto &key : inst.normalizedBlockKeys)
      lastDispatchTime_[keyFromNormalized(key)] = cycle;
    return;
  }
  if (!bk.empty()) {
    for (const auto &raw : bk) {
      if (auto key = normalizeBlockKey(raw, topBlockId))
        lastDispatchTime_[*key] = cycle;
    }
    return;
  }
}

void LoopControl::triggerNextVloops(const DynamicInst &inst, int64_t cycle) {
  const int64_t topBlockId = inst.topBlockId;
  const std::vector<int64_t> &bounds = boundsFor(topBlockId);
  const int64_t depth = static_cast<int64_t>(bounds.size());

  if (inst.isLastInTopBlock) {
    const auto nextTop = nextNonemptyTopBlock(topBlockId + 1);
    if (nextTop && !topBlockVloopStart_.count(*nextTop)) {
      setTopBlockVloop(*nextTop, cycle);
      initTopBlockNestedStarts(*nextTop, cycle);
    }
  }

  if (depth <= 0 || inst.blockEndLevels.empty())
    return;

  const auto &iterStack = inst.iterStack;
  // Every level the instruction belongs to opens its next sibling the same way
  // the historical depth-2/depth-3 cases did: the level-1 sibling keeps the
  // loop1 feedback gap, deeper levels start at the last dispatch of the closing
  // block, and a newly opened block opens its own descendant chain. This is the
  // general form of the 1/2/3 level wiring; depth 1 has no nested block to
  // advance and is therefore a no-op.
  for (int64_t level = 1; level < depth; ++level) {
    const bool closed =
        std::find(inst.blockEndLevels.begin(), inst.blockEndLevels.end(),
                  level) != inst.blockEndLevels.end();
    if (!closed)
      continue;
    if (static_cast<int64_t>(iterStack.size()) < level)
      continue;
    const size_t coordinate = static_cast<size_t>(level - 1);
    if (coordinate >= bounds.size())
      continue;
    const int64_t iteration = iterStack[coordinate];
    if (iteration + 1 >= bounds[coordinate])
      continue;
    std::vector<int64_t> current(iterStack.begin(),
                                 iterStack.begin() + level);
    std::vector<int64_t> next = current;
    next[coordinate] = iteration + 1;
    const SchedulingKey currentKey =
        makeKey(topBlockId, "loop" + std::to_string(level), current);
    const int64_t endCy =
        lastDispatchTime_.count(currentKey) ? lastDispatchTime_[currentKey]
                                            : cycle;
    int64_t nextStart = endCy;
    if (level == 1) {
      const int64_t prevStart =
          vloopStart_.count(currentKey) ? vloopStart_[currentKey] : endCy;
      nextStart = std::max<int64_t>(endCy, prevStart + loop1MinFeedbackGap_);
    }
    openNestedChain(topBlockId, std::move(next), nextStart, level, bounds);
  }
}

bool LoopControl::canDispatch(const DynamicInst &inst, int64_t cycle) {
  const int64_t topBlockId = inst.topBlockId;
  const auto topOpenIt = topBlockBodyOpenTime_.find(topBlockId);
  if (topOpenIt == topBlockBodyOpenTime_.end() || cycle < topOpenIt->second) {
    return false;
  }

  std::optional<SchedulingKey> fallback;
  const SchedulingKey *innerKey = nullptr;
  if (!inst.schedulingKeys.empty())
    innerKey = &inst.schedulingKeys.back();
  else {
    fallback = currentInnerBlockKey(inst);
    if (fallback)
      innerKey = &*fallback;
  }
  if (!cfg_.theoreticalLimitVloopOnly) {
    if (innerKey) {
      const auto openIt = bodyOpenTime_.find(*innerKey);
      if (openIt == bodyOpenTime_.end() || cycle < openIt->second) {
        return false;
      }
    }
  }

  const int64_t iterId = inst.iterStack.empty() ? 0 : inst.iterStack.back();
  if (!cfg_.theoreticalLimitMode && !cfg_.theoreticalLimitVloopOnly) {
    if (innerKey) {
      if (iterId == 0 && !blockBaseCycle_.count(*innerKey))
        blockBaseCycle_[*innerKey] = cycle;
      const auto baseIt = blockBaseCycle_.find(*innerKey);
      if (baseIt == blockBaseCycle_.end())
        return false;
      if (cycle < baseIt->second + iterId * innermostIterDispatchStride_)
        return false;
    }
  }

  return true;
}
} // namespace vfsim
