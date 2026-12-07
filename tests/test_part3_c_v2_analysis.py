"""C v2共同支持与消融状态关联诊断。"""
import pandas as pd
import pytest
from src.common.analysis import runtime as a
from src.part3_c_v2 import analysis as c

def test_common_width_is_image_weighted_and_rejects_lost_profiles():
    rows=[]
    for key,number,width in [('a',0,2),('a',1,4),('b',0,9),('c',0,100)]:
        for method in ['RAW','candidate']:
            rows.append(dict(sample_id=key,profile_id=number,method=method,
                             status='ambiguous_crossings' if key=='c' and method=='candidate' else 'measurable',width_10_90_px=width))
    values,n=c.common_width(pd.DataFrame(rows),['RAW','candidate'])
    assert n==3 and values=={'RAW':6.,'candidate':6.}


def test_transitions_association_is_exhaustive_not_just_ambiguous():
    rows=[]
    for key,full,no_rgb,no_sh in [('a','ambiguous_crossings','ambiguous_crossings','measurable'),
                                ('b','weak_contrast','measurable','measurable'),
                                ('c','measurable','measurable','measurable')]:
        for m,s in zip(c.METHODS,['measurable',full,no_sh,no_rgb]):
            rows.append(dict(sample_id=key,profile_id=0,method=m,status=s))
    counts,lost=c.transitions(pd.DataFrame(rows))
    assert counts['count'].sum()==3
    assert dict(zip(lost.sample_id,lost.association))=={'a':'only_no_sharpen_measurable','b':'both_ablations_measurable'}
    with pytest.raises(ValueError):c.transitions(pd.DataFrame(rows[:-1]))


def test_direction_implementations_do_not_import_each_other():
    import ast
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    for name, forbidden in [('src/part3_b/analysis.py','src.part3_c'),
                            ('src/part3_c_v2/analysis.py','src.part3_b'),
                            ('src/common/analysis/runtime.py','src.part3_')]:
        imports=[node.module or '' for node in ast.walk(ast.parse((root/name).read_text()))
                 if isinstance(node,ast.ImportFrom)]
        assert not any(module.startswith(forbidden) for module in imports)
