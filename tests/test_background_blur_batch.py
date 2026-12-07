import numpy as np
import pytest
from pipelines.background_blur.prepare_all import automatic_focus,zoom_around,prepare
from pipelines.background_blur import run as app


def test_automatic_focus_deterministic_roi_in_foreground_not_model_comparison():
    z=np.tile(np.linspace(1,5,640,dtype=np.float32),(480,1))
    xy=automatic_focus(z,5)
    assert xy==automatic_focus(z.copy(),5)
    assert 64<=xy[0]<640-64 and 64<=xy[1]<480-64
    assert xy[0]<320
    assert zoom_around(xy)[2]-zoom_around(xy)[0]==180
    for point in [[0,0],[639,479]]:
        x0,y0,x1,y1=zoom_around(point)
        assert 0<=x0<x1<=640 and 0<=y0<y1<=480


def test_generated_config_cannot_replace_original_or_existing_file(tmp_path):
    with pytest.raises(ValueError,match='under outputs'):prepare(tmp_path/'cases.yaml')
    with pytest.raises(ValueError,match='under outputs'):prepare(app.ROOT/'configs/background_blur/static.yaml')


def test_preparation_added_without_changing_frozen_static_application_sources():
    assert not any('prepare_all' in name for name in app.sources())
