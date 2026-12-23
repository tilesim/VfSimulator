from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Any, Iterable
from vfsimulator.core.execution.instruction import DynamicInstruction
from vfsimulator.core.execution.expansion import DynamicExpander, _resolve_iters
from vfsimulator.core.execution.optimization import hoist_loop_invariants
from vfsimulator.core.params.types import UarchParameters
from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG
from vfsimulator.api.common.schema import AffineExpression, CanonicalInstruction, CanonicalLoop, CanonicalMembar, CanonicalNode, CanonicalOperand, CanonicalVfInfo, InstructionClass, SourceLocation, StorageKind

class ValueStorageLookup:
    """Resolve declared Canonical identities; identifiers have no naming semantics."""

    def __init__(self, values):
        if values is None:
            raise TypeError('Canonical value declarations are required')
        self.storage_by_id = {name: value['storage'] for name, value in values.items()}

    def storage_of(self, name):
        if name not in self.storage_by_id:
            raise ValueError(f'Undeclared Canonical value: {name!r}')
        return self.storage_by_id[name]

    def is_register(self, name):
        return self.storage_of(name) == StorageKind.REGISTER

    def is_predicate(self, name):
        return self.storage_of(name) == StorageKind.PREDICATE_REGISTER

    def is_renameable(self, name):
        return self.storage_of(name) in (StorageKind.REGISTER, StorageKind.PREDICATE_REGISTER)

    def is_ub(self, name):
        return self.storage_of(name) == StorageKind.UB

    def is_scalar(self, name):
        return self.storage_of(name) == StorageKind.SCALAR

class CanonicalCoreCompatibilityError(ValueError):

    def __init__(self, issues: Iterable[str]) -> None:
        self.issues = tuple(issues)
        super().__init__(f"CanonicalVfInfo uses semantics not yet supported by the current Python Core: {'; '.join(self.issues)}")

def _source_location(location: SourceLocation | None) -> dict[str, Any] | None:
    if location is None:
        return None
    return {'source': location.source, 'line': location.line, 'column': location.column, 'path': location.path}

def _affine_expression(expression: AffineExpression) -> dict[str, Any]:
    return {
        'constant': expression.constant,
        'terms': [{'variable_id': term.variable_id, 'coefficient': term.coefficient} for term in expression.terms]
    }

@dataclass(frozen=True)
class StaticProgram:
    linear: list[dict[str, Any]]
    values: dict
    bounds: dict[int, list[int]]


class CoreLoweringPass:
    """Emit the flat sequence consumed by DynamicExpander directly from Canonical."""

    def lower(self, vf_info: CanonicalVfInfo) -> StaticProgram:
        self.ensure_current_core_compatible(vf_info)
        ub_core_ids = {}
        occupied_ids = set(vf_info.values)
        for object_id in vf_info.storage_objects:
            candidate = f'__canonical_ub__{object_id}'
            while candidate in occupied_ids:
                candidate += ':ub'
            ub_core_ids[object_id] = candidate
            occupied_ids.add(candidate)
        values: dict[str, dict[str, Any]] = {
            definition_id: {
                'value_id': definition_id,
                'logical_id': value.logical_id,
                'storage': value.storage.value,
                'dtype': value.dtype,
                'shape': list(value.shape),
                'producer_node_id': value.producer_node_id,
                'storage_object_id': value.storage_object_id
            } for definition_id,
            value in vf_info.values.items() if value.storage != StorageKind.UB
        }
        for object_id, storage_object in vf_info.storage_objects.items():
            dtype = next(
                (value.dtype for value in vf_info.values.values() if value.storage_object_id == object_id),
                None
            )
            core_id = ub_core_ids[object_id]
            values[core_id] = {
                'value_id': core_id,
                'logical_id': object_id,
                'storage': StorageKind.UB.value,
                'dtype': dtype,
                'shape': list(storage_object.shape),
                'storage_object_id': object_id
            }
        linear = []
        bounds = {}
        loop_id = 0
        block_id = 0

        def visit(nodes, stack, parent_bounds=None):
            nonlocal loop_id, block_id
            for node in nodes:
                item = self._lower_node(node, ub_core_ids)
                item.update(pc=len(linear), depth=len(stack), loop_stack=list(stack))
                linear.append(item)
                if not isinstance(node, CanonicalLoop):
                    continue

                current = loop_id
                loop_id += 1
                count = _resolve_iters(node.count, vf_info.params)
                unroll = vf_info.params.get(node.unroll, node.unroll)
                if isinstance(unroll, float) and unroll.is_integer():
                    unroll = int(unroll)
                if not isinstance(unroll, str) and (not isinstance(unroll, int) or unroll < 1):
                    raise ValueError(f'Invalid unroll={unroll} for loop {node.loop_id}')
                nested = any(isinstance(child, CanonicalLoop) for child in node.body)
                if nested and unroll != 1:
                    raise ValueError(f"Only innermost loop can unroll. Loop '{node.loop_id}' has unroll={unroll}.")
                item.update(type='loop_begin', op='VLOOPv2', depth=len(stack) + 1,
                            loop_id=current, iters=count, unroll=unroll, is_innermost=not nested)
                # A top block tracks the first nested loop at each depth.
                branch = parent_bounds
                if not stack:
                    if node.block_repeat:
                        block_id += count
                    else:
                        branch = bounds[block_id] = []
                        block_id += 1
                if branch is not None:
                    branch.append(count)
                    parent_bounds = None
                visit(node.body, (*stack, current), branch)
                linear.append(dict(type='loop_end', op='VLOOPv2', pc=len(linear),
                                   depth=len(stack) + 1, loop_id=current, name=node.loop_id,
                                   loop_stack=list(stack)))

        visit(vf_info.context, ())
        return StaticProgram(linear, values, bounds or {0: []})

    def ensure_current_core_compatible(self, vf_info: CanonicalVfInfo) -> None:
        issues: list[str] = []

        def resolve(value: int | str) -> int | None:
            if isinstance(value, int) and (not isinstance(value, bool)):
                return value
            if isinstance(value, str):
                if value in vf_info.params:
                    return int(vf_info.params[value])
                try:
                    return int(value, 10)
                except ValueError:
                    return None
            return None

        def visit(nodes: Iterable[CanonicalNode], depth=0) -> None:
            for node in nodes:
                if isinstance(node, CanonicalInstruction):
                    spec = DEFAULT_INSTRUCTION_CATALOG.lookup(node.opcode)
                    if spec is None and node.instruction_class != InstructionClass.COMPUTE:
                        issues.append(f'unknown {node.instruction_class.value} instruction {node.instruction_id} cannot use Core ISA classification')
                    if node.instruction_class == InstructionClass.CONTROL:
                        issues.append(f'control instruction {node.instruction_id} is not a Membar node')
                    continue
                if isinstance(node, CanonicalMembar):
                    continue
                unroll = resolve(node.unroll)
                count = resolve(node.count)
                if node.block_repeat:
                    children = [child for child in node.body if isinstance(child, CanonicalLoop)]
                    if depth or unroll != 1 or count is None or count <= 0:
                        issues.append(f'block_repeat loop {node.loop_id} requires top level, unroll 1 and a positive count')
                    if len(children) != 1 or children[0].block_repeat or any(isinstance(x, CanonicalLoop) for x in children[0].body):
                        issues.append(f'block_repeat loop {node.loop_id} requires one unnested row loop')
                    elif any(isinstance(x, CanonicalInstruction) for x in node.body[node.body.index(children[0]) + 1:]):
                        issues.append(f'block_repeat loop {node.loop_id} has instructions after the row loop')
                has_nested_loop = any((isinstance(child, CanonicalLoop) for child in node.body))
                if unroll is not None and unroll > 1 and has_nested_loop:
                    issues.append(f'non-innermost loop {node.loop_id} cannot use unroll={node.unroll}')
                if unroll is not None and unroll > 1 and (count is not None) and (count % unroll != 0):
                    issues.append(f'loop {node.loop_id} count={node.count} is not divisible by unroll={node.unroll}')
                visit(node.body, depth + 1)
        visit(vf_info.context)
        if issues:
            raise CanonicalCoreCompatibilityError(issues)

    def _lower_node(self, node: CanonicalNode, ub_core_ids: dict[str, str]) -> dict[str, Any]:
        if isinstance(node, CanonicalInstruction):
            return {
                'type': 'inst',
                'op': node.opcode,
                'form': node.form,
                'src': [self._lower_operand(item, ub_core_ids) for item in node.inputs],
                'dst': [self._lower_operand(item, ub_core_ids) for item in node.outputs],
                'static_instruction_id': node.instruction_id,
                'instruction_class': node.instruction_class.value,
                'attributes': dict(node.attributes),
                'memory_accesses': self._memory_accesses(node),
                'source_location': _source_location(node.source_location)
            }
        if isinstance(node, CanonicalMembar):
            return {
                'type': 'membar',
                'barrier': node.barrier,
                'static_instruction_id': node.instruction_id,
                'source_location': _source_location(node.source_location)
            }
        return {
            'name': node.loop_id,
            'iters_raw': node.count,
            'unroll_raw': node.unroll,
            'block_repeat': node.block_repeat,
            'induction': {
                'variable_id': node.induction.variable_id,
                'start': node.induction.start,
                'step': node.induction.step
            },
            'carried_values': [{
                'logical_id': item.logical_id,
                'entry_value_id': item.entry_value_id,
                'back_edge_value_id': item.back_edge_value_id,
                'exit_value_id': item.exit_value_id
            } for item in node.carried_values],
            'source_location': _source_location(node.source_location)
        }

    @staticmethod
    def _lower_operand(operand: CanonicalOperand, ub_core_ids: dict[str, str]) -> str:
        if operand.memory_access is not None:
            return ub_core_ids[operand.memory_access.base_object_id]
        return operand.value_id

    @staticmethod
    def _memory_accesses(node: CanonicalInstruction) -> list[dict[str, Any]]:
        accesses: list[dict[str, Any]] = []
        for direction, operands in (('input', node.inputs), ('output', node.outputs)):
            for index, operand in enumerate(operands):
                memory = operand.memory_access
                if memory is None:
                    continue
                accesses.append({
                    'direction': direction,
                    'operand_index': index,
                    'value_id': operand.value_id,
                    'base_object_id': memory.base_object_id,
                    'offset': _affine_expression(memory.offset),
                    'access_kind': memory.access_kind.value,
                    'span': memory.span,
                    'address_unit_bytes': memory.address_unit_bytes,
                    'alias_group': memory.alias_group,
                    'address_state_id': memory.address_state_id,
                    'update_mode': memory.update_mode,
                    'post_update_delta_bytes': _affine_expression(memory.post_update_delta_bytes) if memory.post_update_delta_bytes is not None else None
                })
        return accesses


@dataclass(frozen=True)
class PreparedProgram:
    instructions: tuple[DynamicInstruction, ...]
    values: dict
    params: dict
    top_block_loop_bounds: dict
    empty_top_blocks: set[int]
    fallback_dtype: str
    linear_inst_count: int
    compiler_optimization_stats: dict = field(default_factory=dict)
    repeat_top_blocks: dict = field(default_factory=dict)
    total_top_blocks: int | None = None


def prepare_layout(vf_info, db, uarch: UarchParameters):
    vf_info, stats = hoist_loop_invariants(vf_info)
    static = CoreLoweringPass().lower(vf_info)
    layout = DynamicExpander(
        static.linear, vf_info.params, pdb=db,
        structured_dynamic_instruction_limit=uarch.canonical_dynamic_instruction_limit,
    )
    program = PreparedProgram(
        instructions=(), values=static.values, params=layout.params,
        top_block_loop_bounds=static.bounds, empty_top_blocks=set(),
        fallback_dtype=layout.fallback_dtype, linear_inst_count=len(static.linear),
        compiler_optimization_stats=stats, repeat_top_blocks=layout.repeat_top_blocks,
        total_top_blocks=max(1, layout.total_top_blocks),
    )
    return vf_info, layout, program


def expand_program(layout, program):
    layout.prepare_structured_stream()
    hidden = {node['name'] for node in layout.nodes if node.get('block_repeat')}
    instructions = tuple(DynamicInstruction.from_expanded(node, hidden)
                         for node in layout._structured_stream)
    return replace(program, instructions=instructions, empty_top_blocks=layout.empty_top_block_ids())


def prepare_program(vf_info, db, uarch: UarchParameters):
    _, layout, program = prepare_layout(vf_info, db, uarch)
    return expand_program(layout, program)
