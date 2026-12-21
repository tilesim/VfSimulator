// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: CANN-1.0

#include "native/api/cce/affine.h"
#include "native/api/cce/source.h"
#include "native/api/input_api.h"
#include "native/api/json/serialization.h"
#include "native/core/execution/engine.h"
#include "native/core/execution/scoring_stream.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>

namespace {
using namespace vfsim;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

class Inputs {
public:
  Inputs() {
    root = std::filesystem::temp_directory_path() /
           ("vfsim_cce_test_" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);
  }
  ~Inputs() {
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
  }
  CanonicalVfInfo
  parse(const std::string &source, const std::string &kernel = {},
        const std::unordered_map<std::string, int64_t> &params = {}) {
    const auto path = root / (std::to_string(serial++) + ".cce");
    {
      std::ofstream file(path);
      file << source;
    }
    return InputAPI::loadCce(path, kernel, params);
  }
  void rejects(const std::string &source, const std::string &message) {
    try {
      parse(source);
    } catch (const std::exception &error) {
      require(std::string(error.what()).find(message) != std::string::npos,
              "Unexpected CCE error: " + std::string(error.what()));
      return;
    }
    throw std::runtime_error("CCE input must be rejected: " + source);
  }
  std::filesystem::path root;

private:
  int serial = 0;
};

const CanonicalInstruction &inst(const CanonicalNode &node) {
  return std::get<CanonicalInstruction>(node.payload);
}
const CanonicalLoop &loop(const CanonicalNode &node) {
  return *std::get<std::shared_ptr<const CanonicalLoop>>(node.payload);
}
const CanonicalLoopCarriedValue &carried(const CanonicalLoop &l,
                                         const std::string &logical) {
  for (const auto &value : l.carriedValues)
    if (value.logicalId == logical)
      return value;
  throw std::runtime_error("Missing loop-carried value " + logical);
}
std::string scope(const std::string &body) {
  return "void vf(__ubuf__ float *p, __ubuf__ float *q) { __VEC_SCOPE__ {"
         "vector_f32 a,b,c; vector_bool mask,pred;" +
         body + "}}";
}

// Build the same AABB instruction order either through the unroller or by
// spelling out all loads followed by all stores in a larger induction step.
std::string offsetLoop(int factor, bool manual) {
  const int lanes = manual ? factor : 1;
  std::string decl, loads, stores;
  for (int lane = 0; lane < lanes; ++lane) {
    const auto v = "v" + std::to_string(lane);
    const auto address = "64*i+" + std::to_string(64 * lane);
    decl += "vector_f32 " + v + ";";
    loads += "vlds(" + v + ",p," + address + ",NORM);";
    stores += "vsts(" + v + ",q,512*j+" + address + ",NORM_B32,m);";
  }
  return scope(decl + "vector_bool m=pset_b32(PAT_ALL);"
                      "for(int j=0;j<2;++j){\n#pragma unroll " +
               std::to_string(manual ? 1 : factor) +
               "\nfor(int i=0;i<8;i+=" + std::to_string(lanes) + "){" +
               loads + stores + "}}");
}

void offsetUpdates(Inputs &in) {
  ParamDB db(VFSIM_SOURCE_ROOT);
  const auto &cfg = db.uarch();
  // Compare IDs explicitly: overlapping execution can hide a missing
  // dependency even when the final cycle happens to match.
  auto expand = [&](const CanonicalVfInfo &vf) {
    auto eager = prepareProgram(vf, db, cfg, false);
    auto stream = prepareScoringStream(vf, db, cfg);
    require(stream.cursor != nullptr, "Expected a streamable offset loop");
    DynamicInst event;
    for (const auto &inst : eager.instructions) {
      require(stream.cursor->next(event) && inst.opText() == event.opText() &&
                  inst.iterStack == event.iterStack &&
                  inst.offsetUpdateId == event.offsetUpdateId,
              "Cursor and eager offset dependencies differ");
    }
    require(!stream.cursor->next(event), "Extra cursor event");
    return eager;
  };
  auto checkLoop = [&](int factor, bool manual) {
    auto vf = in.parse(offsetLoop(factor, manual));
    auto p = expand(vf);
    int loads = 0;
    int64_t shared = 0;
    for (const auto &i : p.instructions) {
      if (i.opText() != "VLDS")
        continue;
      if (loads == 0)
        shared = i.offsetUpdateId;
      require(i.iterStack.size() == 2 && i.iterStack[0] == loads / 8 &&
                  i.iterStack[1] == (loads % 8) / factor,
              "Unexpected unroll group");
      require(i.offsetUpdateId == shared && (shared != 0) == (factor < 8),
              "Missing or duplicate offset update in an unroll group");
      ++loads;
    }
    require(loads == 16, "Expected two rows of eight loads");
    Engine eager(p, cfg, db);
    auto plan = prepareScoringStream(vf, db, cfg);
    Engine streamed(plan.program, cfg, db);
    const auto end = eager.run({}, 0).vfEndCycle;
    require(runScoringStream(plan, streamed, 0).vfEndCycle == end,
            "Eager and cursor timing differ");
    return end;
  };
  for (int factor : {1, 2, 4, 8}) {
    const auto automatic = checkLoop(factor, false);
    require(automatic == checkLoop(factor, true),
            "Unroll timing differs from explicit lanes");
  }

  // Reuse the same row twice. Only the first and last loads share
  // an offset. The fourth uses a mode outside the configured set.
  const auto modes = in.parse(R"(
    void vf(__ubuf__ uint8_t *p, __ubuf__ uint8_t *q, __ubuf__ uint8_t *r) {
      __VEC_SCOPE__ {
        vector_u8 a, b, c, d, e;
        for (int j=0; j<2; ++j) {
          #pragma unroll 2
          for (int i=0; i<8; ++i) {
            vlds(a,p,128*i,UNPK_B8);
            vlds(b,q,1024*j+128*i,BRC_B8);
            vlds(c,r,128,UNPK_B8,POST_UPDATE);
            vlds(d,p,128*i,SPLT2CHN_B8);
            vlds(e,p,128*i,BRC_B8);
          }
        }
      }
    })");
  const auto expanded = expand(modes);
  require(expanded.instructions.size() == 80, "Missing mode-specific loads");
  const auto key = expanded.instructions.front().offsetUpdateId;
  require(key != 0, "Expected offset updates for UNPK_B8");
  for (const auto &i : expanded.instructions) {
    const auto &mode = i.catalogModeText();
    const auto &access = i.memoryAccessAt(0);
    const bool implicit = (mode == "UNPK_B8" || mode == "BRC_B8") &&
                          access.updateMode == "none" &&
                          access.offset.terms.size() == 1;
    require(i.offsetUpdateId == (implicit ? key : 0),
            "Mode, reuse and explicit updates must all gate the offset");
  }

  // MEMBAR disables the requested full unroll. Use the effective factor
  // on both paths, and leave explicit post-updates to the address tracker.
  auto fallback = in.parse(scope(R"(
    for (int j=0; j<2; ++j) {
      #pragma unroll 8
      for (int i=0; i<8; ++i) {
        vlds(a,p,64*i,NORM);
        vlds(b,q,64,NORM,POST_UPDATE);
        mem_bar(VST_VLD);
      }
    })"));
  auto fallbackProgram = expand(fallback);
  int implicitLoads = 0, postLoads = 0;
  for (const auto &i : fallbackProgram.instructions) {
    if (i.opText() != "VLDS")
      continue;
    if (i.memoryAccessAt(0).updateMode == "post_update") {
      require(i.offsetUpdateId == 0, "Double counted an explicit update");
      ++postLoads;
    } else {
      require(i.offsetUpdateId != 0, "Ignored the MEMBAR unroll fallback");
      ++implicitLoads;
    }
  }
  require(implicitLoads == 16 && postLoads == 16, "Missing fallback loads");

  auto mixed = in.parse(R"(
    void vf(__ubuf__ float *x, __ubuf__ uint16_t *w) {
      __VEC_SCOPE__ {
        vector_f32 a, b;
        vector_u16 c, d;
        vector_b16 e;
        vector_b32 f;
        for (int j=0; j<2; ++j) {
          #pragma unroll 2
          for (int i=0; i<8; ++i) {
            vlds(a,x,64*i,NORM);
            vlds(c,w,128*i,NORM);
            vlds(e,w,128*i,NORM);
            vlds(f,x,64*i,NORM);
            vlds(d,w,64*i,NORM);
            vlds(b,x,512*j+64*i,NORM);
          }
        }
      }
    })");
  auto p = expand(mixed);
  require(p.instructions.size() == 96, "Unexpected mixed loop size");
  const auto shared = p.instructions.front().offsetUpdateId;
  require(shared != 0, "Missing shared offset");
  for (size_t i = 0; i < p.instructions.size(); ++i) {
    const auto id = p.instructions[i].offsetUpdateId;
    const auto load = (i % 12) / 2;
    if (load == 2 || load == 3)
      require(p.instructions[i].formText() == (load == 2 ? "b16" : "b32") &&
                  !p.instructions[i].memoryAccessAt(0).addressUnitBytes,
              "Bit forms must exercise implicit address unit inference");
    if (load < 4)
      require(id == shared, "Equal FP32/UINT16/B16/B32 byte strides must share");
    else if (load == 4)
      require(id != 0 && id != shared, "Different byte strides must not share");
    else
      require(id == 0, "Advancing address must not add an implicit update");
  }
}

void sourceAndLoops(Inputs &in) {
  const auto vf = in.parse(
      "// source line\nvoid first(){__VEC_SCOPE__{}}\n"
      "void second(uint32_t N){__VEC_SCOPE__{\nvector_f32 a,b;vector_bool "
      "mask=pset_b32(PAT_ALL);\n"
      "#pragma unroll 2\nfor(uint32_t i=2;i<=N;i+=2){vadd(a,b,b,mask);}}}",
      "second", {{"N", 8}});
  const auto &l = loop(vf.context.at(1));
  require(std::get<int64_t>(l.count) == 4 && std::get<int64_t>(l.unroll) == 2 &&
              std::get<int64_t>(l.induction.start) == 2 &&
              std::get<int64_t>(l.induction.step) == 2,
          "CCE loop induction/count/unroll contract");
  require(l.sourceLocation->line == 6 &&
              inst(l.body[0]).sourceLocation->line == 6,
          "CCE source line identity must survive scanning");
  in.rejects("void a(){__VEC_SCOPE__{}}void b(){__VEC_SCOPE__{}}", "Multiple");
  in.rejects(scope("while(1){vadd(a,b,c);}"), "Unsupported CCE statement");
}

void catalogBinding(Inputs &in) {
  auto vf =
      in.parse(scope("mask=pset_b32(PAT_ALL);vlds(a,p,64,NORM,POST_UPDATE);"
                     "vdup(b,a,mask,POS_LOWEST,MODE_ZEROING);vaxpy(b,a,2.0f,"
                     "mask,MODE_ZEROING);"));
  require(inst(vf.context[3]).inputs[0].role == CanonicalOperandRole::Source &&
              inst(vf.context[3]).outputs[0].role ==
                  CanonicalOperandRole::Destination,
          "Read-write operands must have direction-specific roles");
  in.rejects(scope("vadd(a,b);"), "missing");
  in.rejects(scope("mask=pset_b32(PAT_ALL);vdup(a,b,mask,POS_LOWEST);"),
             "variant");
  in.rejects(scope("vlds(a,p,0,123);"), "configuration");
  in.rejects(scope("uint32_t n=1;uint32_t k=n++;"), "scalar side effects");
  in.rejects(scope("uint32_t n=1;uint32_t k=(n+=1);"), "scalar side effects");
  in.rejects(scope("uint32_t n=1;uint32_t k=(n<<=1);"), "scalar side effects");
  in.rejects(scope("uint32_t n=1;mask=pset_b32(PAT_ALL);vdup(a,++n,mask,MODE_ZEROING);"), "scalar");
  in.rejects("void vf(__ubuf__ int16_t *p){__VEC_SCOPE__{"
             "vector_s16 a,out;vector_bool mask=pset_b16(PAT_ALL);"
             "vlds(a,p,0,NORM);vcadd(out,a,mask);}}",
             "int32 destination");
}

void valueAliases(Inputs &in) {
  auto vf =
      in.parse(scope("mask=pset_b32(PAT_ALL);vdup(a,1.0f,mask,MODE_ZEROING);"
                     "b=a;vdup(a,2.0f,mask,MODE_ZEROING);vadd(c,b,a,mask);"));
  require(vf.context.size() == 4,
          "Register alias must not emit an instruction");
  const auto &sum = inst(vf.context[3]);
  require(sum.inputs[0].valueId == inst(vf.context[1]).outputs[0].valueId &&
              sum.inputs[1].valueId == inst(vf.context[2]).outputs[0].valueId &&
              sum.inputs[0].valueId != sum.inputs[1].valueId,
          "Register alias must snapshot the current definition");
  in.rejects("void vf(){__VEC_SCOPE__{vector_f16 a;vector_f32 b;b=a;}}",
             "matching");
}

void loopValueVersions(Inputs &in) {
  auto vf = in.parse(
      scope("mask=pset_b32(PAT_ALL);vadd(a,b,b,mask);for(int i=0;i<2;++i){"
            "for(int j=0;j<3;++j){vadd(a,a,b,mask);}}vadd(c,a,b,mask);"));
  const auto &outer = loop(vf.context[2]);
  const auto &inner = loop(outer.body[0]);
  require(carried(outer, "a").backEdgeValueId ==
                  carried(inner, "a").exitValueId &&
              inst(vf.context[3]).inputs[0].valueId ==
                  carried(outer, "a").exitValueId,
          "Nested loop exits must become enclosing back edges");
  auto first =
      in.parse(scope("mask=pset_b32(PAT_ALL);for(int "
                     "i=0;i<2;++i){vadd(a,b,b,mask);}vadd(c,a,b,mask);"));
  require(!carried(loop(first.context[1]), "a").entryValueId &&
              first.schemaVersion == 2,
          "First loop definition must use an exit-only carry");
  in.rejects(scope("mask=pset_b32(PAT_ALL);for(int "
                   "i=0;i<0;++i){vadd(a,b,b,mask);}vadd(c,a,b,mask);"),
             "undefined");
  auto alias = in.parse(scope("mask=pset_b32(PAT_ALL);vadd(b,a,a,mask);for(int "
                              "i=0;i<2;++i){vadd(c,b,a,mask);b=c;}"));
  require(carried(loop(alias.context[2]), "b").backEdgeValueId ==
              inst(loop(alias.context[2]).body[0]).outputs[0].valueId,
          "Alias back edge may reference a different logical value");
}

void affineAndAddresses(Inputs &in) {
  require(cce::parseAffine("-9223372036854775808", {}, {}).constant ==
              INT64_MIN,
          "Affine constants must preserve the full signed integer range");
  auto expression = cce::parseAffine("(i+j)*64+j*64-8", {}, {"i", "j"});
  require(expression.constant == -8 && expression.terms.size() == 2 &&
              expression.terms[0].coefficient == 64 &&
              expression.terms[1].coefficient == 128,
          "Affine normalization must distribute constant multiplication");
  auto vf = in.parse(scope(
      "__ubuf__ float *r=(__ubuf__ float *)(p+4);"
      "__ubuf__ float *s=r+2;vlds(a,s,1,NORM,POST_UPDATE);"
      "vlds(b,r,0,NORM);vlds(c,((__ubuf__ half *&)s),1,BRC_B16,POST_UPDATE);"));
  const auto &a = *inst(vf.context[0]).inputs[0].memoryAccess;
  const auto &b = *inst(vf.context[1]).inputs[0].memoryAccess;
  const auto &c = *inst(vf.context[2]).inputs[0].memoryAccess;
  require(a.baseObjectId == b.baseObjectId && a.offset.constant == 6 &&
              a.addressStateId != b.addressStateId &&
              a.addressStateId == c.addressStateId &&
              a.postUpdateDeltaBytes->constant == 4 &&
              c.postUpdateDeltaBytes->constant == 2,
          "UB aliases must retain stable bases and independent pointer states");
  in.rejects(scope("for(int i=0;i<2;++i){vlds(a,p,i*i,NORM);}"), "offset");
  in.rejects(scope("for(int i=0;i<2;++i){vlds(a,p,(i-i)*i,NORM);}"), "offset");
  in.rejects(scope("for(int i=0;i<2;++i){__ubuf__ float "
                   "*r=p;vlds(a,r,1,NORM,POST_UPDATE);}"),
             "loop-local");
}

void predicateValues(Inputs &in) {
  auto vf = in.parse(scope("mask=pset_b32(PAT_ALL);vlds(a,p,0,NORM);"
                           "vcmp_gt(pred,a,a,mask);vsel(b,a,a,pred);"
                           "vadd(c,a,b,pset_b32(PAT_ALL));"));
  require(vf.schemaVersion == 2 && vf.context.size() == 6 &&
              inst(vf.context[4]).opcode == "PSET_B32" &&
              inst(vf.context[5]).inputs.back().valueId ==
                  inst(vf.context[4]).outputs[0].valueId,
          "Inline predicate producers must become explicit data dependencies");
  in.rejects(scope("vsel(a,b,c,pred);"), "predicate_live_in_not_supported");
  in.rejects(scope("mask=pset_b32(PAT_ALL);vunknown(a,b,mask);"), "Predicate");
}

void alignState(Inputs &in) {
  auto vf = in.parse(
      scope("vector_align state;vldas(state,p);vldus(a,state,p,64,POST_UPDATE);"
            "vstus(state,1,a,q,POST_UPDATE);vstas(state,q,0,POST_UPDATE);"));
  const auto &first = inst(vf.context[0]);
  const auto &last = inst(vf.context[3]);
  require(std::get<std::string>(first.attributes.at("align_state_id")) ==
                  std::get<std::string>(last.attributes.at("align_state_id")) &&
              last.inputs.empty(),
          "Align state must use shared explicit state attributes");
  in.rejects(scope("vldus(a,state,p);"), "align");
}

void packedAndConversions(Inputs &in) {
  auto packedConfig =
      in.parse("void vf(__ubuf__ half *p){constexpr uint64_t packed="
               "(1ULL<<63)|(1ULL<<16)|1ULL;__VEC_SCOPE__{vector_f16 a;"
               "vector_bool "
               "mask=pset_b16(PAT_ALL);vsstb(a,p,packed,mask,POST_UPDATE);}}");
  require(
      inst(packedConfig.context[1])
              .outputs[0]
              .memoryAccess->postUpdateDeltaBytes->constant == 32,
      "Packed POST_UPDATE must decode unsigned 64-bit configuration values");
  auto vf = in.parse(scope("vlds(a,b,p,8,DINTLV_B32);"));
  const auto &load = inst(vf.context[0]);
  require(load.outputs.size() == 2 &&
              std::get<std::string>(load.attributes.at("catalog_mode")) ==
                  "DINTLV_B32" &&
              load.inputs[0].memoryAccess->span == 512,
          "Packed loads must retain multiple results and explicit spans");
  auto cvt = in.parse(
      "void vf(){__VEC_SCOPE__{vector_f32 a;vector_f16 b;"
      "vector_bool "
      "p=pset_b16(PAT_ALL);vcvt(b,a,p,ROUND_R,RS_DISABLE,PART_EVEN);}}");
  require(inst(cvt.context[1]).opcode == "VCVT_F32_TO_F16",
          "Conversion opcode specialization");
  in.rejects("void vf(){__VEC_SCOPE__{vector_f16 a,b;vector_bool "
             "p=pset_b16(PAT_ALL);vcvt(a,b,p,ROUND_R,RS_DISABLE,PART_EVEN);}}",
             "form");
  in.rejects(scope("vlds(a,a,p,8,DINTLV_B32);"), "distinct");
}

json::Value normalizeSourcePaths(const json::Value &value) {
  if (value.isObject()) {
    json::Value::Object out;
    for (const auto &[key, child] : value.asObject())
      out.emplace(key, key == "path" ? json::Value("<cce>")
                                     : normalizeSourcePaths(child));
    return out;
  }
  if (value.isArray()) {
    json::Value::Array out;
    for (const auto &child : value.asArray())
      out.push_back(normalizeSourcePaths(child));
    return out;
  }
  return value;
}

void predicateMemoryAndMasks(Inputs &in) {
  const auto literal = in.parse(
      scope("vector_f32 f;mask=pset_b32(PAT_ALL);vadds(a,b,1.25f,mask);"));
  const auto &scalar = inst(literal.context[1]).inputs[1];
  require(literal.values.at(scalar.valueId).storage ==
              CanonicalStorageKind::Scalar,
          "Floating suffix must not bind to a vector named f");
  auto vf = in.parse("void vf(__ubuf__ uint32_t *spill){__VEC_SCOPE__{"
                     "vector_bool p;__ubuf__ uint32_t *slot=spill+8;"
                     "plds(p,slot,-32,NORM);psts(p,slot,32,NORM);}}");
  const auto &load = inst(vf.context[0]);
  const auto &store = inst(vf.context[1]);
  require(load.inputs[0].memoryAccess->offset.constant == 0 &&
              store.outputs[0].memoryAccess->offset.constant == 64 &&
              load.inputs[0].memoryAccess->addressUnitBytes == 1 &&
              load.inputs[0].memoryAccess->span == 32,
          "Predicate spill pointer aliases and byte offsets must use distinct "
          "units");
  for (const auto *body :
       {"movp_b32(a);", "plds(a,p,0,NORM);",
        "plds(mask,p,0,NORM,INVALID_UPDATE);", "plds(mask,p,0,BRC_B32);"})
    in.rejects(scope(body), "");
}

void canonicalContractFixtures() {
  const auto root =
      std::filesystem::path(VFSIM_SOURCE_ROOT) / "VFtest/cce/contracts";
  for (const auto *name : {"mixed",
                           "loop_invariants",
                           "alias",
                           "packed",
                           "post_update",
                           "align",
                           "conversion",
                           "movp",
                           "predicate_spill",
                           "predicate_logic",
                           "ordinary_vector_types",
                           "vector_reductions",
                           "vector_conversions",
                           "vector_conversion_views",
                           "vector_a5_address",
                           "vector_a5_immediate",
                           "vector_a5_memory_wrappers",
                           "vector_a5_predicates",
                           "vector_a5_software",
                           "vector_a5_distributions",
                           "vector_a5_predicate_memory"}) {
    const auto vf = InputAPI::loadCce(root / (std::string(name) + ".cce"));
    const auto expected = json::parseFile(
        std::filesystem::path(VFSIM_SOURCE_ROOT) /
        "VFtest/canonical/cce_expected" / (std::string(name) + ".json"));
    require(normalizeSourcePaths(encodeCanonicalVfInfoJson(vf)) == expected,
            "CCE Canonical contract fixture mismatch: " + std::string(name));
  }
}
} // namespace

int main() {
  Inputs inputs;
  sourceAndLoops(inputs);
  offsetUpdates(inputs);
  catalogBinding(inputs);
  valueAliases(inputs);
  loopValueVersions(inputs);
  affineAndAddresses(inputs);
  predicateValues(inputs);
  alignState(inputs);
  packedAndConversions(inputs);
  predicateMemoryAndMasks(inputs);
  canonicalContractFixtures();
}
