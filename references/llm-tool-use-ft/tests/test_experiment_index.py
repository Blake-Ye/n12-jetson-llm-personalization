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
    assert len(rows)==23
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
    assert len(pairs)==127
    assert len({(p['platform'],frozenset((p['left'],p['right']))) for p in pairs})==127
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


def table(name):
    with (index.OUT/name).open() as stream:
        return list(csv.DictReader(stream))


def test_generalization_protocols_do_not_mix():
    from collections import Counter
    rows=table('generalization.csv')
    assert Counter(r['dataset'] for r in rows)=={
        'conditional-v1':16,'conditional-v1-subset':2,'closure':3,'e4-confirmation':4}
    assert len({r['dataset_sha256'] for r in rows})==3
    for r in rows:
        assert int(r['strict_count'])==int(r['stop_pass'])+int(r['continue_pass'])
        assert 2*int(r['pair_strict_count'])<=int(r['strict_count'])<=200
        assert int(r['parallel_n'])==(100 if r['dataset']=='conditional-v1' else 0)
    assert {(r['dataset'],int(r['strict_count'])) for r in rows
            if r['platform']=='Jetson' and r['model']=='1.7B E3 Q8'}=={('closure',169),('e4-confirmation',165)}


def test_error_partitions_and_live_denominators():
    errors=table('errors.csv')
    assert len(errors)==48
    for r in errors:
        assert sum(int(r[k]) for k in ('plan','summary_only','diagnosis_only','diagnosis_and_summary','other'))==int(r['failed'])
    assert len(table('training.csv'))==9
    live=table('live.csv')
    assert len(live)==6 and sum(int(r['valid']) for r in live)==27
    cpu=next(r for r in live if r['scenario']=='cpu')
    assert (cpu['attempts'],cpu['valid'],cpu['valid_hits'])==('5','2','2')


def test_e4_in_main_table_and_paired_results():
    e4={r['model']:r for r in table('metrics.csv') if 'E4' in r['model']}
    assert {k:int(v['strict_count']) for k,v in e4.items()}=={'1.7B E4 Q4':356,'1.7B E4 Q8':375}
    row=next(r for r in table('paired.csv') if r['left']=='1.7B E4 Q8' and r['right']=='1.7B E3 Q8')
    assert (row['wins'],row['losses'])==('28','10')
    assert float(row['strict_pp_low'])<0<float(row['strict_pp_high'])
