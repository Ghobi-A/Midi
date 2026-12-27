"""Older audio utilities, kept but separate from the symbolic-music library.

Nothing under :mod:`creative_audio_lab` outside this package imports it, and it
is not covered by the stability promise in ``docs/PYTHON_API.md``. Everything
except :mod:`.midi` and :mod:`.separation`'s backend lookup needs an optional
extra (``audio``, ``separation``, ``spleeter`` or ``upscaling``).
"""
