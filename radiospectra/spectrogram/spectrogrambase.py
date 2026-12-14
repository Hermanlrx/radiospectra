from radiospectra.exceptions import SpectraMetaValidationError
from radiospectra.mixins import NonUniformImagePlotMixin, PcolormeshPlotMixin
from ndcube import NDCube

__all__ = ["SpectrogramCube"]


class SpectrogramCube(NonUniformImagePlotMixin, PcolormeshPlotMixin, NDCube):
    """
    Base spectrogram class backed by `ndcube.NDCube`.

    Parameters
    ----------
    data : `numpy.ndarray`
        2D spectrogram array.
    wcs : `astropy.wcs.wcsapi`
        Some WCS
    meta : `dict-like`, optional
        Metadata for the spectrogram.
    """
    def __init__(self, data, wcs, meta=None, **kwargs):
        super().__init__(data, wcs=wcs, meta=meta, **kwargs)

    @property
    def times(self):
        return self.axis_world_coords("time")[0]

    @property
    def frequencies(self):
        return self.axis_world_coords("em.freq")[0]