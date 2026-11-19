"""Define the xaitk_jatic package"""

import importlib
import importlib.metadata
import importlib.util
import sys
import warnings
from datetime import datetime
from types import ModuleType

__version__ = importlib.metadata.version(__name__)

# Time delay deprecation
if datetime.now() > datetime(2027, 2, 1):
    sys.exit(
        "*\n*** Please install the `xaitk-saliency` package. `xaitk-jatic` has"
        " been deprecated and functionality has been moved to"
        " `xaitk-saliency.interop.maite` (`xaitk-saliency` v0.16.0+).",
    )
else:
    warnings.warn(
        "`xaitk-jatic` has been deprecated and will fail to import on"
        " 2027/02/01. Please switch to using `xaitk-saliency.interop.maite`"
        " (`xaitk-saliency` v0.20.0+)",
        DeprecationWarning,
        stacklevel=2,
    )

    # Maps legacy xaitk-jatic paths (modules and symbols) to xaitk-saliency endpoints
    xaitk_endpoint_mappings = {
        "xaitk_jatic.interop.image_classification.model.JATICImageClassifier": (
            "xaitk_saliency.interop.maite.image_classification._model.MAITEImageClassifier"
        ),
        "xaitk_jatic.interop.object_detection.dataset.JATICDetectionTarget": (
            "xaitk_saliency.interop.maite.object_detection._maite_object_detection_dataset.MAITEDetectionTarget"
        ),
        "xaitk_jatic.interop.object_detection.dataset.JATICObjectDetectionDataset": (
            "xaitk_saliency.interop.maite.object_detection._maite_object_detection_dataset.MAITEObjectDetectionDataset"
        ),
        "xaitk_jatic.interop.object_detection.dataset.COCOMetadata": (
            "xaitk_saliency.interop.maite.object_detection._coco_maite_object_detection_dataset.COCOMetadata"
        ),
        "xaitk_jatic.interop.object_detection.dataset.COCOJATICObjectDetectionDataset": (
            "xaitk_saliency.interop.maite.object_detection._coco_maite_object_detection_dataset.COCOMAITEObjectDetectionDataset"
        ),
        "xaitk_jatic.interop.object_detection.model.JATICDetector": (
            "xaitk_saliency.interop.maite.object_detection._model.MAITEDetector"
        ),
        "xaitk_jatic.utils.sal_on_dets": ("xaitk_saliency.interop.maite.utils._sal_on_dets"),
    }

    # Build paths based on the prior-defined mappings
    for old_path, new_path in xaitk_endpoint_mappings.items():
        parts = old_path.split(".")

        # Build all parental packages in sys.modules
        parent = sys.modules[parts[0]]
        for part in parts[1:-1]:
            full_name = f"{parent.__name__}.{part}"
            # If this package is not present, add it
            if full_name not in sys.modules:
                pkg = ModuleType(full_name)
                # Virtualize to prevent file system lookup complications
                pkg.__path__ = []
                sys.modules[full_name] = pkg
                setattr(parent, part, pkg)
            # Update/append parent
            parent = sys.modules[full_name]

        # Resolve overall target
        try:
            # Attempt to load as a module
            target_mod = importlib.import_module(new_path)
        except ModuleNotFoundError:
            # Split module from symbol and attempt to load parent
            new_mod, _, new_attr = new_path.rpartition(".")
            try:
                target = getattr(importlib.import_module(new_mod), new_attr)
            except ImportError:
                continue
        else:
            # If loaded as module, assign target
            sys.modules[old_path] = target_mod
            target = target_mod

        setattr(parent, parts[-1], target)

    # Preserve legacy kwcoco availability flag for object_detection.dataset
    sys.modules["xaitk_jatic.interop.object_detection.dataset"].is_usable = (  # type: ignore
        importlib.util.find_spec("kwcoco") is not None
    )
