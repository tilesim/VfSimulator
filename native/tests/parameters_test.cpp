// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/api/common/uarch_validation.h"
#include "native/core/params/loader.h"
#include "native/tests/support.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <tuple>
using namespace vfsim;
namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
void write(const std::filesystem::path &path, const char *text) {
  std::ofstream(path) << text;
}
std::string read(const std::filesystem::path &path) {
  std::ifstream stream(path);
  require(stream.good(), "Expected output file");
  return {std::istreambuf_iterator<char>(stream),
          std::istreambuf_iterator<char>()};
}

void testLoopRefetch(const std::filesystem::path &root) {
  const ParamDB db(VFSIM_SOURCE_ROOT);
  const auto &cfg = db.uarch();
  require(cfg.ifuLoopBufferSize == 32 && cfg.ifuLoopRefetchLatency == 7 &&
              cfg.ifuRefetchOverlapInstructions == 12,
          "Expected A5 loop supply configuration");
  for (const auto *key : {"ifu_loop_buffer_size", "ifu_loop_refetch_latency",
                          "ifu_refetch_overlap_instructions"}) {
    bool rejected = false;
    try {
      resolveUarch(cfg, {{key, int64_t{-1}}});
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    require(rejected, "Negative IFU timing parameter was accepted");
  }

  // Reduce the capacity so this two-instruction loop crosses the threshold.
  const auto file = root / "loop_refetch.cce";
  write(file, R"(void load_loop(__ubuf__ float *x, __ubuf__ float *y) {
    __VEC_SCOPE__ {
      vector_f32 a, b;
      #pragma unroll(1)
      for (uint16_t i = 0; i < 4; ++i) {
        vlds(a, x, i * 64, NORM);
        vlds(b, y, i * 64, NORM);
      }
    }
  })");
  auto vf = InputAPI::loadCce(file);
  vf.uarch["ifu_loop_buffer_size"] = int64_t{2};
  const auto resident = runProgram(vf, db).vfEndCycle;
  vf.uarch["ifu_loop_buffer_size"] = int64_t{1};
  const auto refill = runProgram(vf, db).vfEndCycle;
  require(refill > resident, "Refetch must delay a nonresident loop");
  vf.uarch["ifu_loop_refetch_latency"] = cfg.ifuLoopRefetchLatency + 1;
  require(runProgram(vf, db).vfEndCycle == refill + 3,
          "Only the three loop back edges should pay the extra cycle");
  vf.uarch["ifu_loop_refetch_latency"] = int64_t{0};
  require(runProgram(vf, db).vfEndCycle == resident,
          "Disabling refetch must restore resident loop timing");
}

void testAddressResources(const std::filesystem::path &root) {
  const ParamDB db(VFSIM_SOURCE_ROOT);
  const auto &cfg = db.uarch();
  const auto changed = parseUarch({{"lsu_special_load_issue_width", int64_t{2}},
                                   {"idu_offset_update_width", int64_t{3}},
                                   {"idu_offset_ready_latency", int64_t{4}}},
                                  cfg);
  require(changed.lsuSpecialLoadIssueWidth == 2 &&
              changed.iduOffsetUpdateWidth == 3 &&
              changed.iduOffsetReadyLatency == 4,
          "Address parameters must be loaded from the architecture");
  for (const char *key : {"lsu_special_load_issue_width", "idu_offset_update_width",
                          "idu_offset_ready_latency"}) {
    for (int64_t invalid : {0, -1}) {
      bool rejected = false;
      try {
        resolveUarch(cfg, {{key, invalid}});
      } catch (const std::runtime_error &) {
        rejected = true;
      }
      require(rejected, "Invalid issue width or ready latency was accepted");
    }
  }

  // Two independent unpack loads fit the default load ports and UB bandwidth.
  const auto file = root / "unpack.cce";
  write(file, R"(__attribute__((always_inline)) inline [aicore] void load_pair(
    __ubuf__ bfloat16_t *x, __ubuf__ bfloat16_t *y) {
    __VEC_SCOPE__ {
      vector_bf16 a, b;
      vlds(a, x, 0, UNPK_B16);
      vlds(b, y, 0, UNPK_B16);
    }
  })");
  auto vf = InputAPI::loadCce(file);
  vf.uarch["lsu_special_load_issue_width"] = int64_t{1};
  const auto serial = runProgram(vf, db).vfEndCycle;
  vf.uarch["lsu_special_load_issue_width"] = int64_t{2};
  require(runProgram(vf, db).vfEndCycle + 1 == serial,
          "Two unpack slots must allow independent loads to issue together");
  vf.uarch["load_ports"] = int64_t{1};
  require(runProgram(vf, db).vfEndCycle == serial,
          "Unpack slots must still respect the load port budget");
}

void testSpecialLoads(const std::filesystem::path &root) {
  const ParamDB db(VFSIM_SOURCE_ROOT);
  require(resolveUarch(db.uarch(), {{"lsu_unpk_b16_issue_width", int64_t{2}}})
                  .lsuSpecialLoadIssueWidth == 2,
          "Legacy load width should map to the shared budget");
  bool rejected = false;
  try {
    parseUarch({{"lsu_special_load_issue_width", int64_t{1}},
                {"lsu_unpk_b16_issue_width", int64_t{2}}});
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  require(rejected, "Ambiguous special load widths should be rejected");

  const auto file = root / "special_loads.cce";
  auto compare = [&](const char *mode, int64_t expectedDelay) {
    const auto source = std::string(R"(void pair(__ubuf__ float *x, __ubuf__ float *y) {
      __VEC_SCOPE__ {
        vector_f32 a, b;
        vlds(a, x, 0, BRC_B8);
        vlds(b, y, 0, )") + mode + R"();
      }
    })";
    write(file, source.c_str());
    auto vf = InputAPI::loadCce(file);
    const auto normal = runProgram(vf, db).vfEndCycle;
    vf.uarch["lsu_special_load_issue_width"] = int64_t{2};
    require(runProgram(vf, db).vfEndCycle + expectedDelay == normal,
            "Only loads sharing the special slot should serialize");
  };
  compare("US_B8", 1);
  compare("UNPK_B16", 1);
  compare("NORM", 0);
  compare("BLK", 0);

  // Different addressing forms must consume the same per-cycle slot.
  write(file, R"(void pair(__ubuf__ float *x, __ubuf__ float *y) {
    __VEC_SCOPE__ {
      vector_f32 a, b;
      for (int i = 0; i < 16; ++i) {
        vector_address ad = vag_b32(0, 64);
        vld(a, x, ad, BRC_B8);
        vlds(b, y, 64 * i, US_B8);
      }
    }
  })");
  auto mixed = InputAPI::loadCce(file);
  const auto shared = runProgram(mixed, db).vfEndCycle;
  mixed.uarch["lsu_special_load_issue_width"] = int64_t{2};
  require(runProgram(mixed, db).vfEndCycle + 16 == shared,
          "VLD and VLDS should share one special load slot per cycle");
}

void testStoreTiming(const std::filesystem::path &root) {
  const ParamDB db(VFSIM_SOURCE_ROOT);
  for (const auto *op : {"VST", "VSTS"}) {
    const auto &normal = db.inst(op, "uint32", "STORE");
    require(normal.lsuIssueInterval == 1 && normal.ubWriteBeats == 1,
            "Normal stores use a single write beat");
    for (const auto *mode : {"ONEPT_B8", "ONEPT_B16", "PK4_B32"}) {
      const auto &slow = db.inst(op, "uint32", "STORE", mode);
      require(slow.lsuResource == normal.lsuResource &&
                  slow.lsuIssueInterval == 5 && slow.latency == 13,
              "Partial writes hold the shared vector store pipeline");
    }
    for (const auto *mode : {"INTLV_B8", "INTLV_B16", "INTLV_B32"}) {
      const auto &wide = db.inst(op, "uint32", "STORE", mode);
      require(wide.lsuResource == normal.lsuResource &&
                  wide.ubWriteBeats == 2 && wide.lsuIssueInterval == 2 &&
                  wide.storeSetupCycles == 1 && wide.latency == 12,
              "Interleaved writes use two consecutive UB requests");
    }
  }

  const auto file = root / "stores.cce";
  write(file, R"(void stores(__ubuf__ uint32_t *out) {
    __VEC_SCOPE__ {
      vector_u32 x;
      vector_bool p = pset_b32(PAT_ALL);
      vdup(x, 0u, p, MODE_ZEROING);
      vsts(x, out, 0, PK4_B32, p);
      vsts(x, out, 128, NORM_B32, p);
      vsts(x, x, out, 256, INTLV_B32, p);
      vsts(x, x, out, 384, INTLV_B32, p);
      vsts(x, out, 512, NORM_B32, p);
    }
  })");
  auto vf = InputAPI::loadCce(file);
  // Each 512 B store must fit on a 256 B/cycle UB using two beats.
  vf.uarch["ub_bandwidth_bytes_per_cycle"] = int64_t{256};
  const auto output = root / "store_trace";
  runProgram(vf, db, output);
  std::ifstream input(output / "start_by_cycle.json");
  std::vector<int64_t> starts;
  for (std::string line; std::getline(input, line);) {
    const auto event = json::parseString(line);
    if (event.asObject().at("op").asString() == "VSTS")
      starts.push_back(event.asObject().at("cy").asInt());
  }
  require(starts.size() == 5, "Each store must issue exactly once");
  const auto base = starts.front();
  for (auto &cycle : starts)
    cycle -= base;
  require(starts == std::vector<int64_t>({0, 5, 7, 10, 12}),
          "Expected store issue gaps of 5, 2, 3 and 2 cycles");
}

void testParameterReuse(const std::filesystem::path &root) {
  std::filesystem::create_directories(root / "configs");
  write(root / "configs/uarch.json", "{}");
  write(
      root / "configs/isa.json",
      R"({"schema_version":2,"defaults":{"vf_startup_cost":23,"vf_drain_cost":12},"instructions":{"VLDS":{"op_class":"LOAD","forms":{"fp32":{"latency":9}}}}})");
  write(root / "configs/forwarding.json", "{}");
  write(root / "configs/InitiationInterval.json", "{}");
  auto parameters = std::make_shared<const ParamBundle>(loadParameters(root));
  const auto &modes = parameters->vldsImplicitOffsetModes;
  require(modes.size() == 2 && modes.count("NORM") && modes.count("UNPK_B16"),
          "Older ISA files must retain the original offset modes");
  ParamDB first(parameters), second(parameters);
  require(&first.bundle() == &second.bundle(),
          "Runs share the parameter bundle");
  first.forwardingCycles("VLDS", "fp32", "VLDS", "fp32");
  require(!first.warnings().empty() && second.warnings().empty(),
          "Shared parameters keep warnings local");
  second.forwardingCycles("VLDS", "fp32", "VLDS", "fp32");
  require(!second.warnings().empty(), "Each run records its own cache misses");

  const auto vf =
      InputAPI::loadJson(std::filesystem::path(VFSIM_SOURCE_ROOT) /
                         "VFtest/canonical/fixtures/v1_valid_loop.json");
  const auto output = root / "output";
  CoreVfCostModel model(root, output);
  const auto baseline = model.runVfInfo(vf);
  const auto starts = read(output / "start_by_cycle.json");
  auto overridden = vf;
  overridden.uarch["issue_ports"] = int64_t{1};
  overridden.uarch["vreg_num"] = int64_t{1};
  model.runVfInfo(InputAPI::fromCanonical(std::move(overridden)));
  require(model.predictVfCycles(vf) == baseline.vfEndCycle &&
              read(output / "start_by_cycle.json") == starts,
          "Runs reset hardware state and isolate VF overrides");

  write(
      root / "configs/isa.json",
      R"({"schema_version":2,"defaults":{"vf_startup_cost":23,"vf_drain_cost":29},"instructions":{"VLDS":{"op_class":"LOAD","forms":{"fp32":{"latency":9}}}}})");
  CoreVfCostModel updated(root);
  require(model.predictVfCycles(vf) == baseline.vfEndCycle &&
              updated.predictVfCycles(vf) == baseline.vfEndCycle + 17,
          "New models observe configuration updates");
  auto offsetModes = [&](const std::string &list) {
    std::ofstream(root / "configs/isa.json")
        << R"({"schema_version":2,"instructions":{"VLDS":{"op_class":"LOAD","implicit_offset_modes":)"
        << list << R"(,"forms":{"fp32":{"latency":9}}}}})";
    return loadParameters(root).vldsImplicitOffsetModes;
  };
  require(offsetModes("[]").empty(), "Empty mode list must disable inference");
  const auto onlyBrc = offsetModes(R"(["BRC_B8"])");
  require(onlyBrc.size() == 1 && onlyBrc.count("BRC_B8"),
          "The configured modes must replace the legacy defaults");
  for (const auto *invalid : {R"(["BAD_MODE"])", R"(["NORM","NORM"])",
                              R"(["BRC_B8",1])", R"("NORM")"}) {
    bool rejected = false;
    try {
      offsetModes(invalid);
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    require(rejected, "Invalid implicit_offset_modes was accepted");
  }

  std::filesystem::remove_all(root / "configs");
  require(model.predictVfCycles(vf) == baseline.vfEndCycle,
          "Repeated predictions require no parameter files");

  const auto warningVf = InputAPI::loadJson(
      std::filesystem::path(VFSIM_SOURCE_ROOT) /
      "VFtest/canonical/fixtures/timing/"
      "cli_writes_instruction_fallback_warnings_without_vreg_warning.json");
  const auto warningsPath = output / "model_warnings.json";
  model.runVfInfo(warningVf);
  const auto warnings = read(warningsPath);
  std::filesystem::remove(warningsPath);
  model.runVfInfo(warningVf);
  require(read(warningsPath) == warnings, "Runs retain independent warnings");
  std::filesystem::remove(warningsPath);
  model.runVfInfo(vf);
  require(!std::filesystem::exists(warningsPath),
          "Clean runs do not inherit earlier warnings");
}

void testResourceParameters(const std::filesystem::path &root) {
  const auto source = std::filesystem::path(VFSIM_SOURCE_ROOT);
  ParamDB db(source);
  const auto stages = json::parseFile(source / "docs/data/staged_fu_reference.json");
  for (bool isIi : {true, false}) {
    size_t count = 0;
    for (const auto &[a, row] : stages.asObject().at(isIi ? "ii" : "forwarding").asObject()) {
      const auto op = a.substr(0, a.find('.')), form = a.substr(a.find('.') + 1);
      for (const auto &[b, expected] : row.asObject()) {
        const auto next = b.substr(0, b.find('.')), nextForm = b.substr(b.find('.') + 1);
        const auto actual = isIi ? db.initiationInterval(op, form, next, nextForm)
                                 : db.forwardingCycles(op, form, next, nextForm);
        require(actual == expected.asInt(), ("Staged timing mismatch: " + a + " -> " + b).c_str());
        ++count;
      }
    }
    require(count == (isIi ? 1870u : 894u), "Incomplete staged timing reference");
  }
  const auto evidence = json::parseFile(source / "docs/data/sub_exu_timing_migration_20261109.json");
  for (const auto *section : {"original_pair_values", "additional_measured_ii"})
    for (const auto &value : evidence.asObject().at(section).asArray()) {
      const auto &row = value.asObject();
      const auto previous = row.at("previous").asString(), current = row.at("current").asString();
      const auto split = previous.find('.'), otherSplit = current.find('.');
      const auto p = previous.substr(0, split), pf = previous.substr(split+1);
      const auto c = current.substr(0, otherSplit), cf = current.substr(otherSplit+1);
      const auto kind = row.find("kind");
      const auto actual = kind != row.end() && kind->second.asString() == "forwarding"
          ? db.forwardingCycles(p, pf, c, cf) : db.initiationInterval(p, pf, c, cf);
      require(actual == row.at("value").asInt(), "Migrated timing and additional measurements retain their values");
    }
  require(db.inst("VCI", "int32").executionResource == "ADD_DUAL" &&
              db.inst("VCI", "int32").selfIi == 2 &&
              db.inst("VMUL", "fp32").executionResource == "MUL",
          "Instruction profiles carry resource and self-II metadata");
  require(db.forwardingCycles("VADD", "fp32", "VMUL", "fp32") == 3 &&
              db.forwardingCycles("VADD", "fp32", "VEXP", "fp32") == 4 &&
              db.forwardingCycles("VMULL", "int32", "VMULL", "int32") == 5,
          "Resource forwarding and sparse exceptions share lookup semantics");
  const auto stores = json::parseFile(source / "docs/data/compute_store_forwarding_20261109.json");
  for (const auto &value : stores.asObject().at("pairs").asArray()) {
    const auto &row = value.asObject();
    const auto p = row.at("producer").asString(), c = row.at("consumer").asString();
    require(db.forwardingCycles(p.substr(0, p.find('.')), p.substr(p.find('.')+1),
                                c.substr(0, c.find('.')), c.substr(c.find('.')+1)) == row.at("value").asInt(),
            "Compute-to-store migration preserves all configured intervals");
  }
  require(db.forwardingCycles("VCADD", "fp32", "VSSTB", "fp32") == 20 &&
              db.forwardingCycles("PLT", "b32", "PSTS", "b8") == 4 &&
              db.forwardingCycles("VCI", "int32", "VSCATTER", "int32") == 5,
          "Compute-to-store timing covers ungrouped, predicate and scatter inputs");
  auto bundle = std::make_shared<ParamBundle>(db.bundle());
  bundle->isa["VADD"]["fp32"].latency = 14;
  bundle->forwardingByForm["VADD.fp32"]["VSTS.fp32"] = 99;
  bundle->forwardingByForm["VADD.fp32"]["*"] = 98;
  bundle->forwardingOverrides["VADD.fp32"]["VSTS.fp32"] = 97;
  ParamDB changed(bundle);
  for (int i = 0; i < 3; ++i)
    require(changed.forwardingCycles("VADD", "fp32", "VSTS", "fp32") == 12,
            "Current producer latency determines compute-to-store timing before explicit values");
  auto shortBundle = std::make_shared<ParamBundle>(db.bundle());
  shortBundle->isa["VADD"]["fp32"].latency = 1;
  ParamDB shortLatency(shortBundle);
  require(shortLatency.forwardingCycles("VADD", "fp32", "VSTS", "fp32") == 0 &&
              shortLatency.forwardingCycles("VLDS", "fp32", "VSTS", "fp32") == 8,
          "Short compute latency is clamped while LOAD-to-STORE keeps its own timing");
  std::filesystem::create_directories(root / "configs");
  for (const auto *name : {"isa.json", "uarch.json", "forwarding.json", "InitiationInterval.json", "execution_resources.json"})
    std::filesystem::copy_file(source / "configs" / name, root / "configs" / name);
  for (const auto *invalid : {
       R"({"schema_version":1,"ii":{"VADD.fp32":{"VADD.fp32":1}},"forwarding":{}})",
       R"({"schema_version":1,"ii":{"VADD.fp32":{"VMUL.fp32":true}},"forwarding":{}})",
       R"({"schema_version":1,"ii":{},"forwarding":{"VADD.fp32":{"UNKNOWN.fp32":2}}})",
       R"({"schema_version":1,"ii":{},"forwarding":{"UNKNOWN.fp32":{}}})",
       R"({"schema_version":1,"ii":{"fp32":{"VADD":{"VMUL":2}}},"forwarding":{}})"}) {
    write(root / "configs/timing_overrides.json", invalid);
    bool rejected = false;
    try { loadParameters(root); } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "Invalid sparse timing exceptions must fail loading");
  }
}

void testTimingPolicy(const std::filesystem::path &root) {
  const auto source = std::filesystem::path(VFSIM_SOURCE_ROOT);
  std::filesystem::create_directories(root / "configs");
  for (const auto *name : {"isa.json", "uarch.json", "forwarding.json", "InitiationInterval.json",
                           "execution_resources.json", "timing_overrides.json"})
    std::filesystem::copy_file(source / "configs" / name, root / "configs" / name);
  auto policy = json::parseFile(root / "configs/execution_resources.json").asObject();
  auto forwarding = policy.at("forwarding").asObject();
  forwarding["compute_store_offset"] = int64_t{5};
  forwarding["default_offset"] = int64_t{6};
  forwarding["minimum"] = int64_t{1};
  forwarding["fallback_offset"] = int64_t{5};
  forwarding["load_store_interval"] = int64_t{10};
  auto offsets = forwarding.at("pair_offsets").asObject();
  json::Value::Object mathOffsets;
  mathOffsets["ADD_DUAL"] = int64_t{5};
  offsets["LNEXP"] = mathOffsets;
  forwarding["pair_offsets"] = offsets;
  policy["forwarding"] = forwarding;
  auto ii = policy.at("ii").asObject();
  ii["different_resource_interval"] = int64_t{3};
  ii["writeback_collision_penalty"] = int64_t{2};
  policy["ii"] = ii;
  std::ofstream(root / "configs/execution_resources.json") << json::stringify(policy);
  auto intervals = json::parseFile(root / "configs/InitiationInterval.json").asObject();
  intervals["defaults"] = int64_t{5};
  std::ofstream(root / "configs/InitiationInterval.json") << json::stringify(intervals);
  ParamDB db(root);
  require(db.forwardingCycles("VADD", "fp32", "VSTS", "fp32") == 2 &&
              db.forwardingCycles("VADD", "fp32", "VMUL", "fp32") == 1 &&
              db.forwardingCycles("VEXP", "fp32", "VADD", "fp32") == 11,
          "Parameter files determine store, grouped and math forwarding offsets");
  require(db.initiationInterval("VMOV", "fp32", "VADD", "fp32") == 3 &&
              db.initiationInterval("VCI", "int32", "VADD", "fp32") == 2,
          "Cross-resource policy is independent of measured self-II");
  auto bundle = std::make_shared<ParamBundle>(db.bundle());
  bundle->isa["VMUL"]["fp32"].latency = 10;
  for (const auto &[op, latency] : std::vector<std::pair<std::string, int64_t>>{{"CUSTOM_A", 12}, {"CUSTOM_B", 7}}) {
    InstructionProfile profile;
    profile.opClass = "COMPUTE";
    profile.latency = latency;
    profile.resolvedForm = "fp32";
    bundle->isa[op]["fp32"] = profile;
  }
  ParamDB modified(bundle);
  require(modified.initiationInterval("VMUL", "fp32", "VADD", "fp32") == 5 &&
              modified.initiationInterval("CUSTOM_A", "fp32", "CUSTOM_B", "fp32") == 7 &&
              modified.forwardingCycles("CUSTOM_A", "fp32", "CUSTOM_B", "fp32") == 7 &&
              modified.forwardingCycles("VLD_FUTURE", "fp32", "VST_FUTURE", "fp32") == 10,
          "Collision and missing-pair policies use configured coefficients");
  const std::vector<std::tuple<std::string, std::string, json::Value>> invalid = {
      {"forwarding", "compute_store_offset", int64_t{-1}},
      {"forwarding", "fallback_offset", true},
      {"forwarding", "load_store_interval", "6"},
      {"ii", "different_resource_interval", int64_t{0}},
      {"ii", "writeback_collision_penalty", true}};
  for (const auto &[section, field, value] : invalid) {
    auto broken = policy;
    auto fields = broken.at(section).asObject();
    fields[field] = value;
    broken[section] = fields;
    std::ofstream(root / "configs/execution_resources.json") << json::stringify(broken);
    bool rejected = false;
    try { loadParameters(root); } catch (const std::runtime_error &) { rejected = true; }
    require(rejected, "Invalid timing policy coefficients must fail loading");
  }
}
} // namespace
int main() {
  require(supportedUarchFields() ==
              uarchOverrideFieldsForTarget(UarchOverrideTarget::Cpp),
          "Native field bindings must cover the shared contract");
  const auto root =
      std::filesystem::temp_directory_path() /
      std::filesystem::path(
          "vfsim_params_" +
          std::to_string(
              std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(root / "configs");
  write(root / "configs/uarch.json", R"({"issue_ports":1})");
  write(
      root / "configs/isa.json",
      R"({"schema_version":2,"defaults":{"vf_startup_cost":5,"vf_drain_cost":8,"latency":11,"EXU":"ALU","dispatch_exu":"EXU01","op_class":"COMPUTE"},"instructions":{"CUSTOM":{"forms":{"fp32":{}}},"OTHER":{"forms":{"fp32":{"latency":10}}}}})");
  write(root / "configs/forwarding.json",
        R"({"default":5,"forwarding":{"CUSTOM.fp32":{"OTHER.fp32":3}}})");
  write(
      root / "configs/InitiationInterval.json",
      R"({"defaults":1,"InitiationInterval":{"CUSTOM.fp32":{"OTHER.fp32":4}}})");
  ParamDB db(root);
  require(db.isaDefaults().vfStartupCost == 5 &&
              db.isaDefaults().vfDrainCost == 8,
          "VF timing loads ISA defaults");
  require(db.inst("CUSTOM", "fp32").latency == 11 &&
              db.inst("CUSTOM", "fp32").fuType == "ALU",
          "Forms inherit instruction and ISA defaults");
  require(db.forwardingCycles("CUSTOM", "fp32", "OTHER", "fp32") == 3,
          "Qualified forwarding pair is loaded");
  require(db.forwardingCycles("CUSTOM", "fp32", "CUSTOM", "fp32") == 6,
          "Forwarding fallback uses configured offset");
  require(db.initiationInterval("CUSTOM", "fp32", "OTHER", "fp32") == 4,
          "Qualified II pair is loaded");
  require(db.initiationInterval("CUSTOM", "fp32", "CUSTOM", "fp32") == 1,
          "Missing II follows latency policy");
  require(db.forwardingCycles("CUSTOM", "b32", "OTHER", "b32") == 3,
          "Compatible forwarding forms are resolved");
  const auto warnings = db.warnings();
  for (int i = 0; i < 100; ++i) {
    require(db.forwardingCycles("CUSTOM", "fp32", "OTHER", "fp32") == 3 &&
                db.forwardingCycles("CUSTOM", "fp32", "CUSTOM", "fp32") == 6 &&
                db.forwardingCycles("CUSTOM", "b32", "OTHER", "b32") == 3,
            "Cached exact, missing and compatible pairs retain their values");
  }
  const auto cachedWarnings = db.warnings();
  require(warnings.size() == cachedWarnings.size(),
          "Cache hits must not add warnings");
  for (size_t i = 0; i < warnings.size(); ++i)
    require(warnings[i].kind == cachedWarnings[i].kind &&
                warnings[i].fields == cachedWarnings[i].fields &&
                warnings[i].count == cachedWarnings[i].count,
            "Cache hits preserve warning fields and counts");
  write(
      root / "configs/forwarding.json",
      R"({"default":5,"forwarding":{"CUSTOM.fp32":{"OTHER.fp32":8,"OTHER.fp16":2},"CUSTOM.fp16":{"OTHER.fp32":4},"OTHER.fp32":{"*":7},"VLDS.fp32":{"OTHER.fp32":9}}})");
  ParamDB otherDb(root);
  for (int i = 0; i < 2; ++i) {
    require(otherDb.forwardingCycles("CUSTOM", "fp32", "OTHER", "fp32") == 8 &&
                db.forwardingCycles("CUSTOM", "fp32", "OTHER", "fp32") == 3,
            "Forwarding caches must be isolated between parameter instances");
    require(otherDb.forwardingCycles("CUSTOM", "fp32", "OTHER", "fp16") == 2 &&
                otherDb.forwardingCycles("CUSTOM", "fp16", "OTHER", "fp32") ==
                    4,
            "Both producer and consumer forms are part of the cache key");
    require(otherDb.forwardingCycles("OTHER", "fp32", "CUSTOM", "fp32") == 7,
            "Wildcard forwarding is cached");
    require(otherDb.forwardingCycles("VLDUS", "fp32", "OTHER", "fp32") == 9,
            "Forwarding opcode aliases are preserved");
  }
  write(root / "configs/InitiationInterval.json",
        R"({"InitiationInterval":{"CUSTOM.fp32":{"OTHER.fp32":true}}})");
  bool invalid = false;
  try {
    ParamDB broken(root);
  } catch (const std::runtime_error &) {
    invalid = true;
  }
  require(invalid, "Boolean pair timing must fail");
  write(root / "configs/InitiationInterval.json",
        R"({"InitiationInterval":{}})");
  write(root / "configs/uarch.json", R"({"three_ports_mode":false})");
  invalid = false;
  try {
    ParamDB broken(root);
  } catch (const std::runtime_error &) {
    invalid = true;
  }
  require(invalid, "Unknown configuration field must fail");
  require(db.inst("PSTU", "uint32").opClass == "STORE" &&
              db.inst("VLDAS", "fp32").opClass == "LOAD" &&
              db.inst("VLD_FUTURE", "fp32").opClass == "LOAD",
          "Missing ISA entries use Catalog instruction classes");
  for (const auto &warning : db.warnings())
    if (warning.kind == "unsupported_isa_op" &&
        warning.fields.at("op").asString() == "PSTU")
      require(warning.fields.at("used_defaults")
                      .asObject()
                      .at("op_class")
                      .asString() == "STORE",
              "PSTU fallback warning preserves its store classification");
  testLoopRefetch(root);
  testAddressResources(root);
  testSpecialLoads(root);
  testStoreTiming(root);
  testParameterReuse(root / "snapshot");
  testResourceParameters(root / "resources");
  testTimingPolicy(root / "policy");
  std::filesystem::remove_all(root);
  std::cout
      << "Parameter inheritance, pair lookup and format validation passed\n";
}
