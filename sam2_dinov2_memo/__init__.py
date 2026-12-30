"""EMC: SAM2 + DINOv2 streaming open-world object detection.

The package implements SAM2-based proposal generation, frozen DINOv2 feature
extraction, three-channel prototype learning, and self-adaptive category
discovery (SACD). The main model is ``SAM2ISLModel``.
"""
import os as _os
import sys as _sys

_PKG_DIR = _os.path.dirname(_os.path.abspath(__file__))
for p in (_PKG_DIR, _os.path.dirname(_PKG_DIR),
          _os.path.join(_os.path.dirname(_PKG_DIR), "segment-anything-2")):
    if p not in _sys.path:
        _sys.path.insert(0, p)
