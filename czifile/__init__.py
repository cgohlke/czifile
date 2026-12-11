# czifile/__init__.py

from .czifile import *
from .czifile import __all__, __doc__, __version__

# constants and types are repeated for documentation

__version__ = __version__
"""Czifile version string."""

CONVERT_PIXELTYPE = CONVERT_PIXELTYPE
"""Map of (source, target) CziPixelType pairs to converter functions.

:meta hide-value:
"""

OutputType = OutputType
"""Destination for image data."""

SelectionValue = SelectionValue
"""Selection of absolute coordinates along one dimension."""
