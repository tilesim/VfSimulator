"""TileSim's legacy and packaged entries select the same scoring behavior."""
from importlib import import_module
import pytest


@pytest.mark.parametrize('prefix', ['', 'vfsimulator.'])
def test_typed_prediction_respects_stream_switch_and_output_request(tmp_path, prefix):
    api = import_module(prefix+'api.tilesim')
    storage = import_module(prefix+'api.common.schema').StorageKind.REGISTER
    control = import_module(prefix+'core.execution.scoring_stream')
    program = api.VfSimProgram(values={
        'input':api.VfSimValue('input',storage,'fp32'),
        'output':api.VfSimValue('output',storage,'fp32'),
    },body=[api.VfSimInst('VADD',['input','input'],['output'])])
    try:
        control.set_scoring_stream_enabled(False)
        eager = api.predict_from_program(program,dump_results=False)
        control.set_scoring_stream_enabled(True)
        streamed = api.predict_from_program(program,dump_results=False)
        assert eager['raw']['scoring_mode']=='eager'
        assert streamed['raw']['scoring_mode']=='scoring'
        assert streamed['cycles']==eager['cycles']
        assert streamed['raw']['scoring_event_count']==1
        traced = api.predict_from_program(program,out_dir=tmp_path/'trace',dump_results=True)
        assert traced['raw']['scoring_mode']=='eager'
        assert traced['cycles']==eager['cycles']
        assert (tmp_path/'trace'/'trace.json').exists()
    finally:
        control.set_scoring_stream_enabled(False)


def test_packaged_public_switch_controls_public_prediction():
    import vfsimulator as api
    p = api.VfSimProgram(values={
        'a':api.VfSimValue('a',api.StorageKind.REGISTER,'fp32'),
        'b':api.VfSimValue('b',api.StorageKind.REGISTER,'fp32'),
    },body=[api.VfSimInst('VADD',['a','a'],['b'])])
    try:
        api.set_scoring_stream_enabled(True)
        assert api.scoring_stream_enabled()
        assert api.predict_from_program(p,dump_results=False)['raw']['scoring_mode']=='scoring'
    finally:
        api.set_scoring_stream_enabled(False)
