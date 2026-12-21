"""Audit the additional Orin experiments using the same frozen task protocol."""
import math
from statistics import mean
from weighted_report import ROOT, FT, lines, digest, read, audit_row
from plan import compare, event_batches
from guard import check as check_board

DIR = ROOT/'results/sizes-v1'
BLIND = ROOT/'results/e4/blind.jsonl'
LABELS = {
    '06-e3-q4':'0.6B E3 Q4', '06-e4-q4':'0.6B E4 Q4',
    '06-e3-q8':'0.6B E3 Q8', '06-e4-q8':'0.6B E4 Q8',
    '17-e4-q4':'1.7B E4 Q4', '17-e4-q8':'1.7B E4 Q8',
    '4b-e0-q4':'4B E0 Q4', '4b-e3-q4':'4B E3 Q4',
    '4b-e4-q4':'4B E4 Q4', '4b-e4-q8':'4B E4 Q8',
}
ORIGINAL = ('06-e4-q8','4b-e3-q4','4b-e4-q4','4b-e4-q8')
SMALL_Q4 = ('06-e3-q4','06-e4-q4')
ADDED = ORIGINAL + SMALL_Q4
FIELD = ('17-e4-q8','06-e3-q8','06-e4-q8','4b-e0-q4','4b-e4-q4')
REPEATED = ('17-e4-q4',*FIELD)


def model_digest(name):
    if name in ADDED:
        sha, filename = (DIR/'checksums'/f'{name}.sha256').read_text().split()
        assert filename == name[:-3]+'-lora-'+name[-2:]+'.gguf'
        return sha
    return {k:v for v,k in map(str.split,(DIR/'checksums'/'existing.sha256').read_text().splitlines())}[name]


def verify_small_q4():
    cfg = read(DIR/'06-q4-control.json')
    assert cfg['models'] == list(SMALL_Q4) and set(cfg['weights']) == set(SMALL_Q4)
    assert cfg['sha'] == digest(BLIND) and cfg['test_sha256'] == digest(FT/'data/v6/test.jsonl')
    assert cfg['prompt_sha256'] == digest(FT/'prompts/base.md') and cfg['quantization'] == 'Q4_K_M'
    for name, weights in cfg['weights'].items():
        assert weights['training_sha256'] == digest(ROOT/weights['training'])
        assert weights['model_sha256'] == model_digest(name)
        meta = read(DIR/'test'/name/'metadata.json')
        assert meta['build'] == cfg['build'] and meta['sample_period_s'] == .1
        assert meta['port'] == 18081 and meta['pause_s'] == 5 and meta['per_type'] == 0
    return cfg['models']


def verify_design():
    cfg = read(DIR/'freeze.json')
    assert cfg['sha']==digest(BLIND)
    assert cfg['repeat']==read(ROOT/'results/closure/freeze.json')['repeat'] and cfg['rounds']==3
    assert set(cfg['models'])==set(ORIGINAL)|{'06-e3-q8','4b-e0-q4'}
    for run in ('06-e4','4b-e3','4b-e4'):
        t = read(DIR/'training'/run/'train_energy_summary.json')
        reference = FT/'data'/('e4' if run.endswith('e4') else 'conditional-v1/paired')
        assert t['dataset_sha256']==read(reference/'manifest.json')['sha256']
        for split,sha in t['dataset_sha256'].items():
            assert digest(reference/f'{split}.jsonl')==sha
        inputs=(DIR/'training'/run/'inputs.sha256').read_text().splitlines()
        hashes={path:sha for sha,path in map(str.split,inputs)}
        # These are byte-for-byte checks of the training sources, including comments.
        for f in ('train_lora','decision_loss','data_prep','energy_monitor','eval_sft','plan'):
            path=f'train_scripts/{f}.py'
            assert hashes[path]==digest(FT/path),path
        assert t['model_id']==('backbone' if run=='06-e4' else '../n12-weighted-4bB6mqWuig/backbone')
        best = max((m for m in t['val_epoch_metrics'] if 'eval_agent_score' in m),
                   key=lambda m:m['eval_agent_score'])
        assert t['best_checkpoint']==f"sizes-v1/{run}/model/checkpoints/checkpoint-{best['step']}"
        power=lines(DIR/'training'/run/'train_power_samples.jsonl')
        assert math.isclose(power[-1]['cumulative_energy_j'],t['energy']['overall']['energy_j'],abs_tol=.02)
        h = t['hyperparams']
        assert h['decision_weighting'] and h['branch_weighting'] and h['effective_batch_size']==16
        assert t['train_data_stats']['conversations']==1600 and not t['train_data_stats']['truncated_turns']
    # Keep the original protocol immutable. The later controls reuse the same cases.
    return [*cfg['models'], *verify_small_q4()]


def measured_block(records):
    energy = sum(r['board_j'] for r in records)
    seconds = sum(r['wall_ms'] for r in records)/1000
    return dict(seconds_per_query=seconds/len(records),j_per_query=energy/len(records),
                mean_w=energy/seconds,total_j=energy)


def verify_power(row):
    p=row['power_samples_s_w']
    assert len(p)>=2 and all(t1>t0 and min(w0,w1)>0 for (t0,w0),(t1,w1) in zip(p,p[1:]))
    assert math.isclose(sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(p,p[1:])),row['board_j'])
    assert math.isclose((p[-1][0]-p[0][0])*1000,row['wall_ms'])


def blind_costs(path,truth,rows):
    prompt=FT/'prompts/base.md'
    if path.parent==DIR/'confirmation':
        sha=model_digest(path.name.removesuffix('-blind.jsonl'))
        for i,(case,r) in enumerate(zip(truth.values(),rows,strict=True)):
            assert r['model_sha256']==sha and r['system_sha256']==digest(prompt) and i==r['idx']
            audit_row(case,i,prompt.read_text(),r)
    result=measured_block(rows)
    count=sum(r['e2e_strict_ok'] for r in rows)
    return dict(result,j_per_success=result['total_j']/count if count else '')


def signature(row):
    # Tool call IDs are allocated afresh for each Agent request.
    return [(e['role'], e.get('content'), [t['function'] for t in e.get('tool_calls') or []])
            for e in row['events']]


def cache():
    val=lines(FT/'data/v6/val.jsonl')
    truth = {val[i]['case_id']:val[i] for i in (2,5,6,14)}
    ids=list(truth)
    for name in FIELD:
        path=DIR/'cache'/f'{name}-cache.jsonl'
        rows=lines(path)
        assert len(rows)==36
        lookup={(r['rep'],r['mode'],r['case_id']):r for r in rows}
        assert len(lookup)==36
        for mode in ('off','within','prefix'):
            block=[lookup[rep,mode,k] for rep in range(3) for k in ids]
            for r in block:
                verify_power(r)
                assert r['logical']==r['cached']+r['prefill']==sum(t['input'] for t in r['turns'])
                assert r['cached']==sum(t['cached'] for t in r['turns'])
                assert mode!='off' or r['cached']==0
                assert mode!='within' or r['turns'][0]['cached']==0
            cost=measured_block(block)
            prefill=mean(r['prefill'] for r in block)
            if mode=='off':
                base_energy=cost['j_per_query']
                base_seconds=cost['seconds_per_query']
                base_prefill=prefill
            # Compare each trace with its uncached counterpart to expose changes in model behavior.
            matches=sum(signature(r)==signature(lookup[r['rep'],'off',r['case_id']]) for r in block)
            plans=sum(compare(truth[r['case_id']],event_batches(r['events']))['plan_ok'] for r in block)
            yield dict(model=LABELS[name],mode=mode,n=len(block),plan_count=plans,**cost,
                       energy_saved_pct=100*(1-cost['j_per_query']/base_energy),
                       time_saved_pct=100*(1-cost['seconds_per_query']/base_seconds),
                       logical=mean(r['logical'] for r in block),prefill=prefill,
                       cached=mean(r['cached'] for r in block),output=mean(r['output'] for r in block),
                       prefill_saved_pct=100*(1-prefill/base_prefill),
                       same_events_as_off=matches,failed=sum(r['outcome']=='failed' for r in block),
                       source=str(path.relative_to(ROOT)),source_sha256=digest(path))


def thermals():
    blocks={k+'-test' for k in ADDED}
    blocks.update(k+'-blind' for k in verify_design())
    blocks.update(k+'-'+task for k in FIELD for task in ('cache','live','repeat'))
    blocks.update(k+'-load' for k in ADDED if k.startswith('4b-') or k in SMALL_Q4)
    blocks.add('17-e4-q4')  # The first repeat block predates task-specific filenames.
    for name in sorted(blocks):
        path=DIR/'thermal'/f'{name}.thermal.jsonl'
        rows=lines(path)
        assert len(rows)>1
        for r in rows:
            check_board(r,rows[0])
        yield dict(block=name,samples=len(rows),
                   peak_tj=max(r['tj'] for r in rows),min_available_mib=min(r['available_mib'] for r in rows),
                   swap_rise_mib=max(r['swap_mib'] for r in rows)-rows[0]['swap_mib'],
                   oc_events=sum(rows[-1]['oc'])-sum(rows[0]['oc']),
                   source=str(path.relative_to(ROOT)),source_sha256=digest(path))
