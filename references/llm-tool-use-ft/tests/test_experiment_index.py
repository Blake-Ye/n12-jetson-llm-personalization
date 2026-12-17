"""Guard against transposing platform and denominator in the four summary tables."""
import csv
import shutil
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'orin'))
import experiment_index as index


def test_units_and_transcription(tmp_path):
    with (index.OUT/'metrics.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==21
    for row in rows:
        for key in ('strict_fraction','conditional_strict','j_per_success','j_per_query','total_j'):
            row[key]=float(row[key])
        assert row['j_per_query']==pytest.approx(row['total_j']/int(row['n']))
        assert row['j_per_success']==pytest.approx(row['total_j']/int(row['strict_count']))
    for name in ['WEIGHTED_LORA.md','ORIN_WEIGHTED.md','N12_COMPARISON.md','E3_RESULTS.md']:
        shutil.copyfile(ROOT/name,tmp_path/name)
    index.check_tables(rows,tmp_path)
    board=tmp_path/'ORIN_WEIGHTED.md'
    board.write_text(board.read_text().replace('|179.67|','|162.97|'))
    with pytest.raises(ValueError,match='expected 179.67'):
        index.check_tables(rows,tmp_path)


def test_pairing_only_within_platform():
    with (index.OUT/'paired.csv').open() as stream:
        pairs=list(csv.DictReader(stream))
    assert len(pairs)==102
    assert len({(p['platform'],frozenset((p['left'],p['right']))) for p in pairs})==102
    for p in pairs:
        assert float(p['strict_pp'])==pytest.approx((int(p['wins'])-int(p['losses']))/4)
        assert int(p['strict_pp_valid'])==10000
        if p['platform']=='Frigg':
            assert p['j_per_query_low']==p['j_per_query_high']==''
        else:
            assert float(p['j_per_query_low'])<=float(p['j_per_query_high'])


def test_repeat_spread_is_across_rounds():
    from statistics import stdev
    with (index.OUT/'rounds.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    with (index.OUT/'spread.csv').open() as stream:
        summary=list(csv.DictReader(stream))
    assert len(rows)==9 and len(summary)==15
    for s in summary:
        group=[r for r in rows if r['model']==s['model']]
        assert [int(r['round']) for r in group]==[1,2,3]
        assert all(int(r['n'])==40 for r in group)
        v=[float(r[s['metric']]) for r in group]
        assert float(s['sd'])==pytest.approx(stdev(v))
        assert (float(s['minimum']),float(s['maximum']))==(min(v),max(v))
