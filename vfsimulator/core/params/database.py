"""Runtime parameter lookup and caches; configuration I/O lives in loader.py."""

from __future__ import annotations
from dataclasses import InitVar, dataclass
from pathlib import Path
from copy import deepcopy
from typing import Any, Dict, Optional
from .types import InstructionProfile, LoadedParameters
from .loader import load_parameters, merge_parameters
from .uarch import allowed_exu_ports
from .resources import (compute_store_forwarding, forwarding_interval, instruction_banks,
                        issue_interval, resource_stages)
from .fallback import (
    compatible_form,
    form_candidates,
    pair_key_candidates,
    record_warning,
    warning_list,
    fallback_op_class,
    missing_instruction,
    missing_forwarding,
    missing_ii,
)


@dataclass
class ParamDB:
    base_dir: str | None = None
    isa_path: str | None = None
    uarch_path: str | None = None
    forwarding_path: str | None = None
    ii_path: str | None = None
    parameters: InitVar[LoadedParameters | None] = None

    def __post_init__(self, parameters):
        self.base_dir = str(Path(self.base_dir or Path(__file__).resolve().parents[2]))
        data = (
            parameters
            if parameters is not None
            else load_parameters(
                self.base_dir,
                isa_path=self.isa_path,
                uarch_path=self.uarch_path,
                forwarding_path=self.forwarding_path,
                ii_path=self.ii_path,
            )
        )
        self._isa = data.isa
        self._uarch = data.uarch
        self.base_uarch = data.base_uarch
        self.vf_timing = data.vf_timing
        self._defaults = data.isa.get("defaults", {})
        self._insts = data.isa.get("instructions", {})
        self.vlds_implicit_offset_modes = frozenset(
            self._insts.get("VLDS", {}).get("implicit_offset_modes", ("NORM", "UNPK_B16"))
        )
        self._isa_schema_version = data.isa.get("schema_version", 1)
        self.resource_timing = data.resource_timing
        self._fwd_default_offset = data.forwarding.get(
            "default", data.forwarding.get("defaults", self.resource_timing['forwarding']['fallback_offset'])
        )
        self._fwd_table = data.forwarding.get("forwarding", {})
        self._ii_default = data.initiation_interval.get("defaults", self.resource_timing['ii']['different_resource_interval'])
        self._ii_table = data.initiation_interval.get("InitiationInterval", {})
        self.timing_overrides = data.timing_overrides or {'ii': {}, 'forwarding': {}}
        self.execution_resources = tuple(self.resource_timing['groups'])
        self._warnings = {}
        self._inst_param_templates = {}
        self._inst_param_cache = {}
        self._profile_cache = {}
        self._profiles_by_id = {}
        self._forwarding_profile_cache = {}
        self._forwarding_form_cache = {}
        self._ii_profile_cache = {}
        self._next_profile_id = 0
        self._prepare_inst_param_templates()

    def record_warning(self, kind, **payload):
        record_warning(self._warnings, kind, **payload)

    def get_warnings(self):
        return warning_list(self._warnings)

    def _fallback_inst_form_params(self, op, form=None, dtype=None, *, kind):
        op = str(op or "").upper()
        form = self._normalize_form_key(op, form) or self._dtype_to_form(dtype)
        return missing_instruction(
            self._defaults, op, form, dtype, self._warnings, kind
        )

    def _prepare_inst_param_templates(self) -> None:
        """Merge all declared forms once; fallback forms remain lazy."""
        if not self._is_v2_isa():
            return
        for raw_op, raw_node in self._insts.items():
            op = str(raw_op).upper()
            if not isinstance(raw_node, dict):
                continue
            forms = raw_node.get("forms", {}) or {}
            if not isinstance(forms, dict):
                continue
            op_defaults = {k: v for k, v in raw_node.items() if k != "forms"}
            base = merge_parameters(self._defaults, op_defaults)
            for raw_form, raw_params in forms.items():
                form = str(raw_form)
                if not isinstance(raw_params, dict):
                    continue
                merged = dict(base)
                compatible = compatible_form(form)
                if compatible and compatible != form and (compatible in forms):
                    compatible_params = forms.get(compatible, {})
                    if isinstance(compatible_params, dict):
                        merged = merge_parameters(merged, compatible_params)
                merged = merge_parameters(merged, raw_params)
                merged.update(
                    {
                        "op": op,
                        "form": form,
                        "resolved_form": form,
                        "dtype": str(merged.get("dtype") or form),
                    }
                )
                self._inst_param_templates[op, form] = merged

    def get_uarch(self) -> Dict[str, Any]:
        """Return uarch dict as-is."""
        return dict(self._uarch)

    def get_defaults(self) -> Dict[str, Any]:
        """Return ISA defaults section (may be empty)."""
        return dict(self._defaults)

    def get_inst(self, op: str, dtype: str = "fp32") -> Dict[str, Any]:
        """
        Return instruction parameters for given op and dtype.
        Result is merged with ISA defaults (defaults -> inst specific).
        """
        if self._is_v2_isa():
            return self.get_inst_form(op, form=dtype, dtype=dtype)
        opu = op.upper()
        node = self._insts.get(opu, {})
        if not isinstance(node, dict) or dtype not in node:
            return self._fallback_inst_form_params(
                opu, form=dtype, dtype=dtype, kind="unsupported_isa_op"
            )
        inst_params = node.get(dtype, {}) or {}
        if not isinstance(inst_params, dict):
            raise TypeError(
                f"Bad schema for {opu}/{dtype}: expected dict, got {type(inst_params)}"
            )
        merged = merge_parameters(self._defaults, inst_params)
        merged["op"] = opu
        merged["dtype"] = dtype
        return merged

    def _is_v2_isa(self) -> bool:
        return self._isa_schema_version >= 2

    @staticmethod
    def _normalize_form_key(op: str, form: Optional[str]) -> str:
        opu = op.upper()
        if form is None or str(form) == "":
            return ""
        f = str(form)
        if "." in f or ":" in f:
            sep = "." if "." in f else ":"
            lhs, rhs = f.split(sep, 1)
            if lhs.upper() == opu:
                return rhs
        return f

    @staticmethod
    def _dtype_to_form(dtype: Optional[str]) -> str:
        return str(dtype or "fp32")

    @staticmethod
    def _legacy_vcvt_form(op: str) -> Optional[str]:
        mapping = {
            "VCVT_F32_TO_F16": "f32_to_f16",
            "VCVT_F16_TO_F32": "f16_to_f32",
            "VCVT_F32_TO_S32": "f32_to_s32",
            "VCVT_S32_TO_F32": "s32_to_f32",
        }
        return mapping.get(op.upper())

    def _select_v2_form(
        self,
        op: str,
        form: Optional[str] = None,
        dtype: Optional[str] = None,
        *,
        allow_fallback: bool = True,
    ) -> str:
        opu = op.upper()
        node = self._insts.get(opu, {})
        forms = node.get("forms", {}) if isinstance(node, dict) else {}
        if not isinstance(forms, dict):
            if allow_fallback:
                return self._normalize_form_key(opu, form) or self._dtype_to_form(dtype)
            raise KeyError(f"Instruction has no forms: op={opu}")
        candidates = []
        normalized = self._normalize_form_key(opu, form)
        if normalized:
            candidates.extend(form_candidates(normalized))
        elif dtype is not None:
            candidates.extend(form_candidates(self._dtype_to_form(dtype)))
        legacy = self._legacy_vcvt_form(opu)
        if legacy:
            candidates.append(legacy)
        for candidate in candidates:
            if candidate in forms:
                return candidate
        if allow_fallback:
            return candidates[0] if candidates else self._dtype_to_form(dtype)
        raise KeyError(
            f"Instruction form not found: op={opu}, form={form}, dtype={dtype}"
        )

    def _v2_inst_form_params(
        self,
        op: str,
        form: str,
        dtype: Optional[str],
        *,
        requested_form: Optional[str] = None,
    ) -> Dict[str, Any]:
        opu = op.upper()
        node = self._insts.get(opu, {})
        if not isinstance(node, dict):
            raise KeyError(f"Instruction not found: op={opu}")
        forms = node.get("forms", {}) or {}
        inst_params = forms.get(form, {}) if isinstance(forms, dict) else {}
        if not isinstance(inst_params, dict):
            raise TypeError(
                f"Bad schema for {opu}.{form}: expected dict, got {type(inst_params)}"
            )
        normalized_requested = self._normalize_form_key(opu, requested_form) or form
        template = self._inst_param_templates.get((opu, form))
        if template is not None:
            merged = dict(template)
        else:
            op_defaults = {k: v for k, v in node.items() if k != "forms"}
            merged = merge_parameters(self._defaults, op_defaults)
            compatible = compatible_form(normalized_requested)
            if (
                compatible
                and compatible != normalized_requested
                and (compatible in forms)
            ):
                compatible_params = (
                    forms.get(compatible, {}) if isinstance(forms, dict) else {}
                )
                if not isinstance(compatible_params, dict):
                    raise TypeError(
                        f"Bad schema for {opu}.{compatible}: expected dict, got {type(compatible_params)}"
                    )
                merged = merge_parameters(merged, compatible_params)
            merged = merge_parameters(merged, inst_params)
        merged["op"] = opu
        merged["form"] = normalized_requested
        merged["resolved_form"] = form
        merged["dtype"] = str(dtype or merged.get("dtype") or normalized_requested)
        if form != normalized_requested:
            self.record_warning(
                "compatible_isa_form_fallback",
                op=opu,
                requested_form=normalized_requested,
                used_form=form,
            )
        return merged

    def get_inst_form(
        self,
        op: str,
        form: Optional[str] = None,
        dtype: Optional[str] = None,
        allow_fallback: bool = True,
    ) -> Dict[str, Any]:
        """
        Return instruction parameters for a concrete form.

        v2 schema stores per-op forms such as VADD.fp32 or
        VCVT_F32_TO_F16.f32_to_f16.  For v1 configs this falls back to dtype.
        """
        opu = op.upper()
        normalized_form = self._normalize_form_key(opu, form)
        normalized_dtype = str(dtype or normalized_form or "fp32")
        cache_key = (opu, normalized_form, normalized_dtype, bool(allow_fallback))
        cached = self._inst_param_cache.get(cache_key)
        if cached is not None:
            return deepcopy(cached)
        result: Dict[str, Any]
        if self._is_v2_isa():
            if opu not in self._insts:
                if allow_fallback:
                    result = self._fallback_inst_form_params(
                        opu, form=form, dtype=dtype, kind="unsupported_isa_op"
                    )
                    self._inst_param_cache[cache_key] = dict(result)
                    return deepcopy(result)
                raise KeyError(f"Instruction not found: op={opu}")
            node = self._insts.get(opu, {})
            if not isinstance(node, dict):
                if allow_fallback:
                    result = self._fallback_inst_form_params(
                        opu, form=form, dtype=dtype, kind="unsupported_isa_op"
                    )
                    self._inst_param_cache[cache_key] = dict(result)
                    return deepcopy(result)
                raise KeyError(f"Instruction not found: op={opu}")
            forms = node.get("forms", {}) or {}
            if not isinstance(forms, dict):
                raise TypeError(
                    f"Bad schema for {opu}.forms: expected dict, got {type(forms)}"
                )
            selected = self._select_v2_form(
                opu, form=form, dtype=dtype, allow_fallback=allow_fallback
            )
            if selected not in forms and allow_fallback:
                result = self._fallback_inst_form_params(
                    opu, form=selected, dtype=dtype, kind="unsupported_isa_form"
                )
                self._inst_param_cache[cache_key] = dict(result)
                return deepcopy(result)
            result = self._v2_inst_form_params(
                opu, selected, dtype=dtype, requested_form=form
            )
            self._inst_param_cache[cache_key] = dict(result)
            return deepcopy(result)
        legacy_dtype = str(dtype or form or "fp32")
        return self.get_inst(opu, legacy_dtype)

    def resolve_inst(
        self,
        op: str,
        form: Optional[str] = None,
        dtype: Optional[str] = None,
        *,
        instruction_class: str | None = None,
        memory_mode: str | None = None,
    ) -> InstructionProfile:
        opu = str(op or "").upper()
        requested_form = self._normalize_form_key(opu, form) or self._dtype_to_form(
            dtype
        )
        normalized_dtype = str(dtype or requested_form)
        key = (opu, requested_form, normalized_dtype, instruction_class, memory_mode)
        cached = self._profile_cache.get(key)
        if cached is not None:
            return cached
        params = self.get_inst_form(opu, form=requested_form, dtype=normalized_dtype)
        timing = self._insts.get(opu, {}).get("store_mode_timing", {}).get(memory_mode, {})
        mode_latency = params.get("memory_mode_latency", {})
        if memory_mode in mode_latency:
            params = {**params, "latency": mode_latency[memory_mode]}
        op_class = str(params.get("op_class", "")).upper()
        if op_class not in ("LOAD", "STORE", "COMPUTE"):
            unit = str(params.get("unit", "")).upper()
            lsu_op = str(params.get("lsu_op", "")).upper()
            if unit == "LSU" and lsu_op in ("LOAD", "STORE"):
                op_class = lsu_op
            elif unit == "EXU":
                op_class = "COMPUTE"
            else:
                op_class = fallback_op_class(opu)
        if instruction_class is not None:
            if instruction_class not in ("LOAD", "STORE", "COMPUTE"):
                raise ValueError("Unsupported instruction_class")
            op_class = instruction_class
        fu_type = str(params.get("EXU", "ALU")).upper()
        if fu_type not in ("ALU", "SFU"):
            fu_type = "ALU"
        for field, minimum in (("lsu_issue_interval", 1), ("align_state_latency", 0)):
            value = params.get(field, 1)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field} must be an integer >= {minimum}")
        self_ii = next((self._ii_table[a][b] for a,b,_ in pair_key_candidates(
            opu, requested_form, opu, requested_form) if b in self._ii_table.get(a, {})), None)
        profile = InstructionProfile(
            profile_id=self._next_profile_id,
            op=opu,
            requested_form=requested_form,
            resolved_form=str(params.get("resolved_form", requested_form)),
            dtype=normalized_dtype,
            op_class=op_class,
            fu_type=fu_type,
            dispatch_exu=str(params.get("dispatch_exu", "")).upper(),
            latency=int(params.get("latency", 1)),
            allowed_exu_ports=allowed_exu_ports(
                str(params.get("dispatch_exu", "")).upper()
            ),
            lsu_resource=str(params.get("lsu_resource", "")),
            lsu_issue_interval=timing.get("lsu_issue_interval", params.get("lsu_issue_interval", 1)),
            ub_write_beats=timing.get("ub_write_beats", 1),
            store_setup_cycles=timing.get("setup_cycles", 0),
            align_state_latency=int(params.get("align_state_latency", 1)),
            execution_resource=str(params.get("execution_resource", "")) if op_class == 'COMPUTE' else '',
            self_ii=self_ii,
            stages=resource_stages(params, self_ii or self._ii_default) if op_class == 'COMPUTE' else (),
            writeback_banks=instruction_banks(opu),
        )
        if profile.lsu_issue_interval < 1:
            raise ValueError("lsu_issue_interval must be positive")
        self._next_profile_id += 1
        self._profile_cache[key] = profile
        self._profiles_by_id[profile.profile_id] = profile
        return profile

    def has_inst(self, op: str, dtype: str = "fp32") -> bool:
        opu = op.upper()
        node = self._insts.get(opu, {})
        if self._is_v2_isa():
            try:
                node = self._insts.get(opu, {})
                if not isinstance(node, dict):
                    return False
                forms = node.get("forms", {}) or {}
                if not isinstance(forms, dict):
                    return False
                selected = self._select_v2_form(
                    opu, form=dtype, dtype=dtype, allow_fallback=False
                )
                return selected in forms
            except KeyError:
                return False
        return isinstance(node, dict) and dtype in node

    @staticmethod
    def _join_form_key(op: str, form: str) -> str:
        return f"{op.upper()}.{form}"

    @staticmethod
    def _split_form_key(
        op_or_key: str, form: Optional[str]
    ) -> tuple[str, Optional[str]]:
        text = str(op_or_key)
        if form is not None:
            return (text.upper(), str(form))
        for sep in (".", ":"):
            if sep in text:
                lhs, rhs = text.split(sep, 1)
                return (lhs.upper(), rhs)
        return (text.upper(), None)

    def get_forwarding_cycles(
        self,
        producer_op: str,
        consumer_op: str,
        dtype: str = "fp32",
        producer_form: Optional[str] = None,
        consumer_form: Optional[str] = None,
    ) -> int:
        producer = self.resolve_inst(producer_op, producer_form, dtype)
        consumer = self.resolve_inst(consumer_op, consumer_form, dtype)
        return self.get_forwarding_for_profiles(producer, consumer)

    def get_forwarding_for_profiles(
        self, producer: InstructionProfile, consumer: InstructionProfile
    ) -> int:
        self._require_owned_profile(producer)
        self._require_owned_profile(consumer)
        key = (producer.profile_id, consumer.profile_id)
        cached = self._forwarding_profile_cache.get(key)
        if cached is not None:
            return cached
        value = compute_store_forwarding(self.resource_timing, producer, consumer)
        if value is not None:
            self._forwarding_profile_cache[key] = value
            return value
        form_key = (
            producer.op,
            producer.requested_form,
            consumer.op,
            consumer.requested_form,
            consumer.dtype,
        )
        value = self._forwarding_form_cache.get(form_key)
        if value is None:
            value = self._compute_forwarding_cycles(
                producer.op,
                consumer.op,
                dtype=consumer.dtype,
                producer_form=producer.requested_form,
                consumer_form=consumer.requested_form,
            )
            self._forwarding_form_cache[form_key] = value
        self._forwarding_profile_cache[key] = value
        return value

    def _require_owned_profile(self, profile: InstructionProfile) -> None:
        if self._profiles_by_id.get(profile.profile_id) is not profile:
            raise ValueError(
                "InstructionProfile belongs to a different ParamDB instance"
            )

    def issue_overrides_for_profile(self, profile: InstructionProfile):
        """Outgoing constraints retain the producer's issue-time anchor."""
        return self.timing_overrides['ii'].get(f'{profile.op}.{profile.resolved_form}', {})

    def _timing_override(self, kind, p, pf, c, cf):
        for a, b, compatible in pair_key_candidates(p, pf, c, cf):
            value = self.timing_overrides[kind].get(a, {}).get(b)
            if value is not None:
                if compatible:
                    fields = (dict(prev=f'{p}.{pf}', cur=f'{c}.{cf}', used_prev=a, used_cur=b)
                              if kind == 'ii' else dict(producer=f'{p}.{pf}', consumer=f'{c}.{cf}',
                                                        used_producer=a, used_consumer=b))
                    self.record_warning('compatible_ii_pair_fallback' if kind == 'ii' else
                                        'compatible_forwarding_pair_fallback', **fields)
                return value
        return None

    def _compute_forwarding_cycles(
        self,
        producer_op: str,
        consumer_op: str,
        dtype: str = "fp32",
        producer_form: Optional[str] = None,
        consumer_form: Optional[str] = None,
    ) -> int:
        """Resolve forwarding from overrides, explicit values, resources or fallback."""
        p, parsed_pf = self._split_form_key(producer_op, producer_form)
        c, parsed_cf = self._split_form_key(consumer_op, consumer_form)
        pf, cf = parsed_pf or self._dtype_to_form(dtype), parsed_cf or self._dtype_to_form(dtype)
        override = self._timing_override('forwarding', p, pf, c, cf)
        if override is not None:
            return override
        from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG

        spec = DEFAULT_INSTRUCTION_CATALOG.lookup(p)
        if spec is not None and spec.forwarding_opcode is not None:
            direct = self._fwd_table.get(self._join_form_key(p, parsed_pf or dtype), {})
            key = self._join_form_key(c, parsed_cf or dtype)
            if key in direct:
                return max(0, int(direct[key]))
            return self._compute_forwarding_cycles(
                spec.forwarding_opcode, c, dtype, parsed_pf, parsed_cf
            )
        producer_form = parsed_pf
        consumer_form = parsed_cf
        if self._is_v2_isa():
            p_form = self._normalize_form_key(p, producer_form) or self._dtype_to_form(
                dtype
            )
            c_form = self._normalize_form_key(c, consumer_form) or self._dtype_to_form(
                dtype
            )
            p_key = self._join_form_key(p, p_form)
            c_key = self._join_form_key(c, c_form)
            for lookup_p, lookup_c, used_compatible in pair_key_candidates(
                p, p_form, c, c_form
            ):
                prod_map = (self._fwd_table or {}).get(lookup_p, None)
                if isinstance(prod_map, dict) and lookup_c in prod_map:
                    value = max(0, int(prod_map[lookup_c]))
                    if used_compatible:
                        self.record_warning(
                            "compatible_forwarding_pair_fallback",
                            producer=p_key,
                            consumer=c_key,
                            used_producer=lookup_p,
                            used_consumer=lookup_c,
                        )
                    return value
        else:
            prod_map = None
            prod_map = (self._fwd_table or {}).get(dtype, {}).get(p, None)
            if isinstance(prod_map, dict) and c in prod_map:
                return max(0, int(prod_map[c]))
        if self._is_v2_isa():
            producer_key = self._join_form_key(
                p,
                self._normalize_form_key(p, producer_form)
                or self._dtype_to_form(dtype),
            )
            producer_defaults = (self._fwd_table or {}).get(producer_key, {})
            if "*" in producer_defaults:
                return max(0, int(producer_defaults["*"]))
        producer = self.resolve_inst(p, pf, dtype)
        consumer = self.resolve_inst(c, cf, dtype)
        derived = forwarding_interval(self.resource_timing, producer.execution_resource,
                                      consumer.execution_resource, producer.latency)
        if derived is not None:
            if pf != producer.resolved_form or cf != consumer.resolved_form:
                self.record_warning('compatible_forwarding_pair_fallback',
                    producer=f'{p}.{pf}', consumer=f'{c}.{cf}',
                    used_producer=f'{p}.{producer.resolved_form}', used_consumer=f'{c}.{consumer.resolved_form}')
            return derived
        producer = self.get_inst_form(p, form=producer_form, dtype=dtype)
        consumer = self.get_inst_form(c, form=consumer_form, dtype=dtype)
        return missing_forwarding(
            producer, consumer, self._fwd_default_offset,
            self.resource_timing['forwarding']['load_store_interval'], self._warnings
        )

    def get_ii(
        self,
        prev_op: str,
        cur_op: str,
        dtype: str = "fp32",
        prev_form: Optional[str] = None,
        cur_form: Optional[str] = None,
    ) -> int:
        previous = self.resolve_inst(prev_op, prev_form, dtype)
        current = self.resolve_inst(cur_op, cur_form, dtype)
        return self.get_ii_for_profiles(previous, current)

    def get_ii_for_profiles(
        self, previous: InstructionProfile | None, current: InstructionProfile
    ) -> int:
        self._require_owned_profile(current)
        if previous is None:
            return 1
        self._require_owned_profile(previous)
        key = (previous.profile_id, current.profile_id)
        cached = self._ii_profile_cache.get(key)
        if cached is not None:
            return cached
        value = self._compute_ii(
            previous.op,
            current.op,
            dtype=current.dtype,
            prev_form=previous.requested_form,
            cur_form=current.requested_form,
        )
        self._ii_profile_cache[key] = value
        return value

    def _compute_ii(
        self,
        prev_op: str,
        cur_op: str,
        dtype: str = "fp32",
        prev_form: Optional[str] = None,
        cur_form: Optional[str] = None,
    ) -> int:
        """
        Initiation interval for compute issue on the same EXU.

        Semantics:
          cycle(cur_op) >= last_issue(prev_op_on_same_port) + II(prev_op, cur_op)

        Lookup order:
          1) Initiation_Interval.json explicit table:
             InitiationInterval[dtype][PREV_OP][CUR_OP] -> ii
          2) fallback: defaults value in Initiation_Interval.json (default 1 if file missing)
        """
        p, parsed_pf = self._split_form_key(prev_op, prev_form)
        c, parsed_cf = self._split_form_key(cur_op, cur_form)
        prev_form = parsed_pf
        cur_form = parsed_cf
        pf, cf = parsed_pf or self._dtype_to_form(dtype), parsed_cf or self._dtype_to_form(dtype)
        override = self._timing_override('ii', p, pf, c, cf)
        if override is not None:
            return override
        if self._is_v2_isa():
            p_form = self._normalize_form_key(p, prev_form) or self._dtype_to_form(
                dtype
            )
            c_form = self._normalize_form_key(c, cur_form) or self._dtype_to_form(dtype)
            p_key = self._join_form_key(p, p_form)
            c_key = self._join_form_key(c, c_form)
            for lookup_p, lookup_c, used_compatible in pair_key_candidates(
                p, p_form, c, c_form
            ):
                prev_map = (self._ii_table or {}).get(lookup_p, None)
                if isinstance(prev_map, dict) and lookup_c in prev_map:
                    value = max(1, int(prev_map[lookup_c]))
                    if used_compatible:
                        self.record_warning(
                            "compatible_ii_pair_fallback",
                            prev=p_key,
                            cur=c_key,
                            used_prev=lookup_p,
                            used_cur=lookup_c,
                        )
                    return value
        else:
            prev_map = None
            prev_map = (self._ii_table or {}).get(dtype, {}).get(p, None)
            if isinstance(prev_map, dict) and c in prev_map:
                return max(1, int(prev_map[c]))
        previous = self.resolve_inst(p, pf, dtype)
        current = self.resolve_inst(c, cf, dtype)
        derived = issue_interval(self.resource_timing, previous, current)
        if derived is not None:
            if pf != previous.resolved_form or cf != current.resolved_form:
                self.record_warning('compatible_ii_pair_fallback', prev=f'{p}.{pf}', cur=f'{c}.{cf}',
                    used_prev=f'{p}.{previous.resolved_form}', used_cur=f'{c}.{current.resolved_form}')
            return derived
        previous = self.get_inst_form(p, form=prev_form, dtype=dtype)
        current = self.get_inst_form(c, form=cur_form, dtype=dtype)
        return missing_ii(previous, current, self._ii_default,
                          self.resource_timing['ii']['writeback_collision_penalty'], self._warnings)
