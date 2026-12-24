"""Execution-resource and producer/consumer timing rules."""
from __future__ import annotations

from vfsimulator.api.common.instruction_catalog import ArgumentKind, DEFAULT_INSTRUCTION_CATALOG
from .fallback import compatible_form


def instruction_banks(op):
    spec = DEFAULT_INSTRUCTION_CATALOG.lookup(op)
    if spec is None:
        return frozenset()
    banks = {ArgumentKind.REGISTER: 'vector', ArgumentKind.PREDICATE: 'predicate'}
    return frozenset(banks[item.kind] for item in spec.output_operands if item.kind in banks)


def forwarding_interval(rules, producer_group, consumer_group, latency):
    if not producer_group or not consumer_group:
        return None
    policy = rules['forwarding']
    delays = policy.get('fu_delays', {})
    adjustment = max(delays.get(producer_group, {}).get('out', 0),
                     delays.get(consumer_group, {}).get('in', 0))
    offset = policy['pair_offsets'].get(producer_group, {}).get(
        consumer_group, policy['default_offset'] - adjustment)
    return max(policy['minimum'], latency-offset)


def compute_store_forwarding(rules, producer, consumer):
    if producer.op_class == 'COMPUTE' and consumer.op_class == 'STORE':
        return max(0, producer.latency - rules['forwarding']['compute_store_offset'])
    return None


def resource_stages(params, self_ii):
    stages = [(name, spec['offset'], spec['duration'])
              for name, spec in params.get('resource_stages', {}).items()]
    for i, offset in enumerate(params.get('pipeline_offsets', ())):
        stages.append((f"{params['execution_resource']}:{i}", offset, self_ii))
    return tuple(stages)


def stage_interval(previous, current, gap):
    """Ordered access: producer exit minus consumer entry for each shared stage."""
    for name, offset, duration in previous.stages:
        if name == current.execution_resource:
            gap = max(gap, offset + duration)
        for target, start, _ in current.stages:
            if target == name:
                gap = max(gap, offset + duration - start)
    for name, start, _ in current.stages:
        if name == previous.execution_resource and previous.self_ii is not None:
            gap = max(gap, previous.self_ii - start)
    return gap


def issue_interval(rules, previous, current):
    if not previous.execution_resource or not current.execution_resource:
        return None
    policy = rules['ii']
    gap = (previous.self_ii if previous.execution_resource == current.execution_resource
           else policy['different_resource_interval'])
    if gap is None:
        return None
    gap = stage_interval(previous, current, gap)
    if (previous.writeback_banks & current.writeback_banks and
            previous.latency == gap + current.latency):
        gap += policy['writeback_collision_penalty']
    return gap


def validate_resources(rules, overrides, isa):
    if rules.get('schema_version') != 1 or type(rules['schema_version']) is not int:
        raise ValueError('execution_resources requires schema_version=1')
    groups = rules.get('groups')
    if (not isinstance(groups, list) or any(not isinstance(g, str) or not g or g != g.upper() for g in groups)
            or len(set(groups)) != len(groups)):
        raise ValueError('execution_resources.groups must contain unique uppercase resource names')
    forwarding = rules.get('forwarding')
    if not isinstance(forwarding, dict):
        raise ValueError('execution_resources.forwarding must be an object')
    for key in ('minimum', 'default_offset', 'compute_store_offset', 'fallback_offset', 'load_store_interval'):
        if type(forwarding.get(key)) is not int or forwarding[key] < 0:
            raise ValueError(f'execution_resources.forwarding.{key} must be a nonnegative integer')
    delays = forwarding.get('fu_delays', {})
    if not isinstance(delays, dict):
        raise ValueError('fu_delays must be an object')
    for name, spec in delays.items():
        if (name not in groups or not isinstance(spec, dict) or set(spec) != {'in', 'out'}
                or any(type(v) is not int or v < 0 for v in spec.values())):
            raise ValueError(f'Invalid forwarding delays: {name}')
    offsets = forwarding.get('pair_offsets')
    if not isinstance(offsets, dict):
        raise ValueError('execution_resources.forwarding.pair_offsets must be an object')
    for a, row in offsets.items():
        if a not in groups or not isinstance(row, dict):
            raise ValueError(f'Unknown forwarding resource: {a}')
        for b, value in row.items():
            if b not in groups or type(value) is not int or value < 0:
                raise ValueError(f'Invalid forwarding resource offset: {a}->{b}')
    ii = rules.get('ii')
    if not isinstance(ii, dict):
        raise ValueError('execution_resources.ii must be an object')
    for key, minimum in (('different_resource_interval', 1), ('writeback_collision_penalty', 0)):
        if type(ii.get(key)) is not int or ii[key] < minimum:
            raise ValueError(f'execution_resources.ii.{key} must be an integer >= {minimum}')
    instructions = isa.get('instructions', {})
    forms = {}
    for op, node in instructions.items():
        op_forms = node.get('forms', {})
        for form, params in op_forms.items():
            effective = {**isa.get('defaults', {}), **node,
                         **op_forms.get(compatible_form(form), {}), **params}
            resource = effective.get('execution_resource', '')
            if not isinstance(resource, str):
                raise ValueError(f'ISA {op}.{form}.execution_resource must be a string')
            if resource and (resource not in groups or effective.get('op_class', '') != 'COMPUTE'):
                raise ValueError(f'Unknown or non-compute execution resource for {op}.{form}: {resource}')
            stages = effective.get('resource_stages', {})
            pipeline = effective.get('pipeline_offsets', [])
            if (not isinstance(stages, dict) or not isinstance(pipeline, list)
                    or ((stages or pipeline) and not resource)
                    or any(type(v) is not int or v < 0 for v in pipeline)):
                raise ValueError(f'Invalid resource stages: {op}.{form}')
            for name, spec in stages.items():
                if (name not in groups or name == resource or not isinstance(spec, dict)
                        or set(spec) != {'offset', 'duration'}
                        or any(type(v) is not int for v in spec.values())
                        or spec['offset'] < 0 or spec['duration'] < 1):
                    raise ValueError(f'Invalid resource stage: {op}.{form}.{name}')
            forms[f'{op}.{form}'] = effective
    if not overrides:
        overrides.update(schema_version=1, ii={}, forwarding={})
    if overrides.get('schema_version') != 1 or type(overrides['schema_version']) is not int:
        raise ValueError('timing_overrides requires schema_version=1')
    for kind, minimum in (('ii', 1), ('forwarding', 0)):
        table = overrides.get(kind)
        if not isinstance(table, dict):
            raise ValueError(f'timing_overrides.{kind} must be an object')
        for a, row in table.items():
            if a not in forms or not isinstance(row, dict):
                raise ValueError(f'Unknown timing override producer: {a}')
            for b, value in row.items():
                if b not in forms or type(value) is not int or value < minimum:
                    raise ValueError(f'Invalid timing override: {a}->{b}')
                if kind == 'ii' and (a == b or any(forms[key].get('op_class', '') != 'COMPUTE' for key in (a,b))):
                    raise ValueError(f'II overrides require distinct compute forms: {a}->{b}')
