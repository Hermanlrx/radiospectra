from radiospectra.exceptions import SpectraMetaValidationError
from radiospectra.mixins import NonUniformImagePlotMixin, PcolormeshPlotMixin
from ndcube import NDCube

__all__ = ["SpectrogramCube"]


class SpectrogramCube(NDCube):
    """
    Base spectrogram class backed by `ndcube.NDCube`

    Attributes
    ----------
    meta : `dict-like`
        Metadata for the spectrogram.
    data : `numpy.ndarray`
        The spectrogram data itself is a 2D array.
    """

    _registry = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "is_datasource_for"):
            cls._registry[cls] = cls.is_datasource_for

    def __init__(self, data, wcs, meta=None, **kwargs):
        super().__init__(data, wcs=wcs, meta=meta, **kwargs)
