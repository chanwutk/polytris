"""experiments/tools/reference/make_configs.py: a validation sweep config -> a reference-pipeline config."""

from experiments.tools.reference.make_configs import out_dir, reference_doc
from reference.config import parse_reference_config
from tests.profiling.fixtures import sweep_doc


def test_the_generated_config_keeps_the_sweeps_detector_and_workers_only(tmp_path):
    sweep = sweep_doc(tmp_path)
    ref = reference_doc(sweep, 4)
    assert ref['detector'] == sweep['artifacts']['detector'] and ref['tracker'] == 'bytetrackcython'
    assert ref['batch_size'] == 4 and set(ref['system']['stages']) == {'decode', 'detect', 'track'}
    assert all(ref['system']['stages'][n] == sweep['system']['stages'][n] for n in ('decode', 'detect', 'track'))
    assert parse_reference_config(ref).batch_size == 4
    assert out_dir(1).name == 'reference' and out_dir(4).name == 'reference-batch4'
