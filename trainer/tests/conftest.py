"""Rend `ds_covid` importable sans dépendre de testpaths/pythonpath racine (trainer/
n'est pas câblé dans [tool.pytest.ini_options] du pyproject.toml, cf. TODO.md #11)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import tensorflow as tf  # noqa: E402

# Two logical devices, to test the training on several GPUs without any (test_devices.py).
# Must be done before TensorFlow starts.
tf.config.set_logical_device_configuration(
    tf.config.list_physical_devices("CPU")[0], [tf.config.LogicalDeviceConfiguration()] * 2
)
