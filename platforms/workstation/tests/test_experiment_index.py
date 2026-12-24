"""Guard against transposing platform and denominator in the four summary tables."""
import csv
import itertools
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'analysis'))
import experiment_index as index
import size_metrics as sizes
from math import comb


def test_units_and_transcription(tmp_path):
    with (index.OUT/'metrics.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==23+len(sizes.ADDED)
    for row in rows:
        for key in ('strict_fraction','conditional_strict','j_per_success','j_per_query','total_j'):
            row[key]=float(row[key])
        assert row['j_per_query']==pytest.approx(row['total_j']/int(row['n']))
        assert row['j_per_success']==pytest.approx(row['total_j']/int(row['strict_count']))
    for name in ['WEIGHTED_LORA.md','ORIN_WEIGHTED.md','N12_COMPARISON.md','E3_RESULTS.md']:
        shutil.copyfile(ROOT/'docs/reports'/name,tmp_path/name)
    index.check_tables(rows,tmp_path)
    board=tmp_path/'ORIN_WEIGHTED.md'
    board.write_text(board.read_text().replace('|179.67|','|162.97|'))
    with pytest.raises(ValueError,match='expected 179.67'):
        index.check_tables(rows,tmp_path)


def test_pairing_only_within_platform():
    with (index.OUT/'paired.csv').open() as stream:
        pairs=list(csv.DictReader(stream))
    assert len(pairs)==comb(14+len(sizes.ADDED),2)+36
    assert len({(p['platform'],frozenset((p['left'],p['right']))) for p in pairs})==comb(14+len(sizes.ADDED),2)+36
    runs=table('metrics.csv')
    expected={(platform,frozenset(pair)) for platform in ('Frigg','Jetson')
              for pair in itertools.combinations([r['model'] for r in runs if r['platform']==platform],2)}
    assert expected=={(p['platform'],frozenset((p['left'],p['right']))) for p in pairs}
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
    assert len(rows)==3*len(index.REPS) and len(summary)==5*len(index.REPS)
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
        'conditional-v1':16,'conditional-v1-subset':2,'closure':3,'e4-confirmation':6+len(sizes.ADDED)}
    assert len({r['dataset_sha256'] for r in rows})==3
    for r in rows:
        assert int(r['strict_count'])==int(r['stop_pass'])+int(r['continue_pass'])
        assert 2*int(r['pair_strict_count'])<=int(r['strict_count'])<=200
        assert int(r['parallel_n'])==(100 if r['dataset']=='conditional-v1' else 0)
    assert {(r['dataset'],int(r['strict_count'])) for r in rows
            if r['platform']=='Jetson' and r['model']=='1.7B E3 Q8'}=={('closure',169),('e4-confirmation',165)}


def test_conditional_intervals_use_paired_requests():
    groups={(r['dataset'],r['model']):r for r in table('generalization.csv') if r['platform']=='Jetson'}
    pairs=table('conditional_paired.csv')
    expected={(split,frozenset((a,b))) for (split,a),(other,b) in itertools.combinations(groups,2)
              if split==other}
    assert len(pairs)==len(expected)
    for p in pairs:
        split=p['dataset']
        expected.remove((split,frozenset((p['left'],p['right']))))
        a,b=(groups[split,p[k]] for k in ('left','right'))
        assert float(p['pair_pp'])==int(a['pair_strict_count'])-int(b['pair_strict_count'])
        assert float(p['strict_pp'])==pytest.approx((int(a['strict_count'])-int(b['strict_count']))/2)
        assert int(p['pair_pp_valid'])==int(p['strict_pp_valid'])==10000


def test_navigation_links():
    pages=[ROOT/'README.md',ROOT/'results/README.md',index.OUT/'README.md',*ROOT.glob('docs/**/*.md')]
    pages.extend(ROOT.glob('platforms/*/README.md'))
    pages.extend((ROOT/'platforms/jetson/agent_and_chat'/name) for name in
                 ('README.md', 'models/README.md', 'runtime/README.md'))
    pages.extend([ROOT/'analysis/README.md', ROOT/'report/README.md', index.OUT/'overview.md',
                  index.OUT/'4bit.md'])
    for path in pages:
        for link in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' not in link and not link.startswith('#'):
                assert (path.parent/link.split('#')[0]).exists(), (path,link)


def test_error_partitions_and_live_denominators():
    errors=table('errors.csv')
    assert len(errors)==50+2*len(sizes.ADDED)
    for r in errors:
        assert sum(int(r[k]) for k in ('plan','summary_only','diagnosis_only','diagnosis_and_summary','other'))==int(r['failed'])
    assert len(table('training.csv'))==12
    live=table('live.csv')
    assert len(live)==6*(1+len(sizes.FIELD))
    assert sum(int(r['valid']) for r in live if r['model']=='1.7B E3 Q8')==27
    assert all(0<=int(r['valid_hits'])<=int(r['valid'])<=5 for r in live)
    cpu=next(r for r in live if r['scenario']=='cpu')
    assert (cpu['attempts'],cpu['valid'],cpu['valid_hits'])==('5','2','2')


def test_e4_in_main_table_and_paired_results():
    e4={r['model']:r for r in table('metrics.csv') if '1.7B E4' in r['model']}
    assert {k:int(v['strict_count']) for k,v in e4.items()}=={'1.7B E4 Q4':356,'1.7B E4 Q8':375}
    row=next(r for r in table('paired.csv') if r['left']=='1.7B E4 Q8' and r['right']=='1.7B E3 Q8')
    assert (row['wins'],row['losses'])==('28','10')
    assert float(row['strict_pp_low'])<0<float(row['strict_pp_high'])


def test_added_runs_reconcile_with_sources():
    models={r['model']:r for r in table('metrics.csv') if r['platform']=='Jetson'}
    for key in sizes.ADDED:
        m=models[sizes.LABELS[key]]
        assert m['predictions']==f'results/sizes-v1/test/{key}/predictions.jsonl'
        assert int(m['n'])==400 and m['predictions_sha256']==index.digest(ROOT/m['predictions'])
    for r in table('generalization.csv'):
        if r['platform']=='Jetson':
            assert float(r['total_j'])==pytest.approx(200*float(r['j_per_query']))
            assert float(r['total_j'])==pytest.approx(int(r['strict_count'])*float(r['j_per_success']))
    cache=table('cache.csv')
    assert len(cache)==3*len(sizes.FIELD)
    for r in cache:
        assert int(r['n'])==12
        assert float(r['logical'])==pytest.approx(float(r['cached'])+float(r['prefill']))
        if r['mode']=='off':
            assert float(r['cached'])==float(r['energy_saved_pct'])==0
    for r in table('thermal.csv'):
        assert index.digest(ROOT/r['source'])==r['source_sha256']


def test_small_controls_complete_the_four_bit_matrix():
    models = {r['model']: r for r in table('metrics.csv')
              if r['platform']=='Jetson' and r['model'].endswith(' Q4')}
    assert set(models) == {f'{size} {method} Q4' for size in ('0.6B', '1.7B', '4B')
                           for method in ('Minimal', 'Neither', 'E0', 'E3', 'E4')}
    confirmed = {r['model']: r for r in table('generalization.csv')
                 if r['dataset']=='e4-confirmation' and r['platform']=='Jetson'}
    thermal = {r['block'] for r in table('thermal.csv')}
    for name in sizes.verify_small_q4():
        label = sizes.LABELS[name]
        assert {name + '-' + phase for phase in ('load', 'test', 'blind')} <= thermal
        main = models[label]
        score = index.read(ROOT/main['summary'])
        assert score['count'] == int(main['n']) == 400
        for metric, field in [('sample_f1', 'sample_f1'), ('plan', 'plan_accuracy'),
                              ('diagnosis_macro_f1', 'diagnosis_macro_f1'), ('mean_w', 'mean_board_w')]:
            assert float(main[metric]) == pytest.approx(score[field])
        assert int(confirmed[label]['conditional_n']) == 200
        assert int(confirmed[label]['pair_n']) == 100
        assert confirmed[label]['dataset_sha256'] == index.digest(sizes.BLIND)
    content = (index.OUT/'4bit.md').read_text()
    assert content.count('/400|') == 15
    assert '8-bit' not in content


def test_task_energy_reconciles_with_board_totals():
    board = {r['model']: r for r in table('metrics.csv') if r['platform'] == 'Jetson'}
    tasks = table('by_task.csv')
    assert {r['model'] for r in tasks} == board.keys()
    for label, score in board.items():
        parts = [r for r in tasks if r['model'] == label]
        assert len(parts) == 4 and all(int(r['n']) == 100 for r in parts)
        assert sum(int(r['passed']) for r in parts) == int(score['strict_count'])
        total = sum(float(r['joules']) * int(r['n']) for r in parts)
        assert total == pytest.approx(float(score['total_j']))


def test_precision_match_requires_equal_text_and_observations():
    import energy_analysis
    a = dict(case_id='a', turn_outputs=['x'], observations=[], board_j=1, server_turns=[])
    b = dict(a, case_id='b')
    c = dict(a, case_id='c')
    low = [a, b, c]
    high = [dict(a, board_j=2), dict(b, observations=[1]), dict(c, turn_outputs=['y'])]
    runs = {'1.7B E4 Q4': (None, low, None), '1.7B E4 Q8': (None, high, None)}
    row, = index.energy_analysis.matched_precision(runs)
    assert row['matched'] == 1 and row['increase_pct'] == 100
    high.reverse()
    with pytest.raises(ValueError, match='Unpaired'):
        list(energy_analysis.matched_precision(runs))


def test_fresh_precision_pairs():
    for suffix, n, count in [("", 400, 15), ("_condition", 200, 7)]:
        rows = table("precision"+suffix+".csv")
        index_by_model = {r["model"]:r for r in rows}
        pairs = table("precision"+suffix+"_delta.csv")
        assert len(rows)==len(index_by_model)==2*count and len(pairs)==count
        for pair in pairs:
            hi,lo = (index_by_model[pair[k]] for k in ("left","right"))
            assert hi["model"].endswith(" Q8") and hi["model"][:-1]+"4"==lo["model"]
            assert int(hi["n"])==int(lo["n"])==n
            assert "results/jetson-q8/" in hi["source" if suffix else "predictions"]
            assert float(pair["strict_pp"])==pytest.approx(100*(int(hi["strict_count"])-int(lo["strict_count"]))/n)
            for r in [hi,lo]:
                assert float(r["j_per_success"])==pytest.approx(float(r["total_j"])/int(r["strict_count"]))
    health=table("precision_health.csv")
    assert len(health)==37 and all(float(r["peak_tj"])<67 and int(r["min_available_mib"])>=700 for r in health)


def test_directory_map_and_board_deployment():
    """Check the deploy list without SSH, CUDA, a model or a running server."""
    import subprocess
    guide = subprocess.check_output([ROOT/"n12", "map"], text=True)
    for folder in ("platforms/data_generation", "platforms/jetson", "platforms/workstation", "analysis", "results/closure",
                   "platforms/jetson/agent_and_chat", "platforms/data_generation/teacher_distillation",
                   "platforms/data_generation/dataset_builders"):
        assert Path(folder).name + "/" in guide and (ROOT/folder).is_dir()
    # Compare the guide with the actual files, including shared training links.
    for folder in ("platforms/jetson/agent_and_chat/n12_chat", "platforms/workstation/lora_training",
                   "platforms/data_generation/teacher_distillation"):
        listing = subprocess.check_output([ROOT/"n12", "map", folder], text=True)
        names = {line.split()[0] for line in listing.splitlines()[1:]}
        assert names == {p.name for p in (ROOT/folder).glob("*.py")}
    board = ROOT/"platforms/jetson"
    files = subprocess.check_output([board/"deploy.sh", "--list"], text=True).splitlines()
    sources = [ROOT/f for f in files]
    assert len({f.name for f in sources}) == len(sources)
    assert set(sources) == {p for p in board.glob("*/*") if p.parent.name not in {"tests", "agent_and_chat"}
                            and p.suffix in {".py", ".sh", ".cu"}}
    shipped = {f.name for f in sources}
    for script in [*sources, board/"deploy.sh"]:
        for ref in re.findall(r'orin/([\w.-]+\.(?:py|sh|cu))\b', script.read_text()):
            assert ref in shipped, (script, ref)
