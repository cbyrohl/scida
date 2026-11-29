import dask
import dask.array as da
import numpy as np
import pytest
from astropy.io import fits

from scida.io.fits import fitsrecords_to_daskarrays


@pytest.mark.unit
def test_fits_table_columns_preserve_values_across_chunks():
    table = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="ID", format="J", array=[7, 3, 6, 1, 4]),
            fits.Column(name="CX", format="D", array=[0.2, -0.5, 0.8, 1.0, -0.1]),
        ]
    )
    with dask.config.set({"array.chunk-size": "16B"}):
        columns = fitsrecords_to_daskarrays(table.data)

    assert set(columns) == {"ID", "CX"}
    for name, column in columns.items():
        assert isinstance(column, da.Array)
        assert column.chunks == ((2, 2, 1),)
        assert column.dtype == table.data[name].dtype
        np.testing.assert_array_equal(column.compute(), table.data[name])
