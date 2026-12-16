"""
The reference pipeline's config (reference/main.py): the detector, the tracker, and the system.

    detector    execution's detector section (type and that type's fields)
    tracker     the tracker p002 uses for the reference tracks (bytetrackcython)
    batch_size  frames per detector call; 1 (the default) is p002's per-frame detect()
    system      queue_maxsize and procs (and gpu for detect) of decode, detect, track
"""

from dataclasses import dataclass
from typing import Any

import yaml

from execution.config import ConfigError, Detector, System, _check_type, _keys, parse_detector, parse_system

STAGES = ('decode', 'detect', 'track')


@dataclass(frozen=True)
class ReferenceConfig:
    detector: Detector
    tracker: str
    batch_size: int
    system: System


def parse_reference_config(data: Any) -> ReferenceConfig:
    """Validate an already-parsed YAML document."""
    data = _keys(data, {'detector', 'tracker', 'system'}, 'config', {'batch_size'})
    # The default is p002's: one frame per detector call.
    batch_size = _check_type(data.get('batch_size', 1), int, 'batch_size')
    if batch_size < 1:
        raise ConfigError(f'batch_size: must be >= 1, got {batch_size}')
    return ReferenceConfig(detector=parse_detector(data['detector'], 'detector'),
                           tracker=_check_type(data['tracker'], str, 'tracker'),
                           batch_size=batch_size,
                           system=parse_system(data['system'], STAGES))


def load_reference_config(path: str) -> ReferenceConfig:
    """Read and validate the YAML file at path."""
    with open(path) as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigError(f'{path}: invalid YAML: {e}') from e
    return parse_reference_config(data)
