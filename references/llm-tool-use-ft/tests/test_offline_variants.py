import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from offline_variants import mapped, summary_v2

def test_threshold_context():
    obs=[dict(tool='get_jetson_status',ok=True,data={'temperatures_c':{'cpu-thermal':85,'gpu-thermal':60}})]
    accept=lambda txt: summary_v2({'source':'rule'},txt,obs)
    assert accept('CPU temperature exceeds 80 C.')
    assert accept('CPU temperature is above the thermal limit of 80 C.')
    assert accept('CPU temperature is 85 C.')
    assert not accept('CPU temperature is 80 C.')
    assert not accept('CPU temperature exceeds 81 C.')
    assert not accept('GPU temperature exceeds 80 C.')
    assert not accept('CPU and GPU temperatures exceed 80 C.')
    assert not accept('CPU temperature is 97 C and exceeds 80 C.')
    assert not accept('CPU temperature is below the 80 C limit.')
    assert not accept('GPU usage exceeds 80%.')

def test_load_comparison():
    obs=[dict(tool='get_top_processes',ok=True,data={'processes':[{'cpu_percent':28.8}]})]
    assert summary_v2({},'Top CPU 28.8%, below the 80% high-CPU threshold.',obs)
    assert not summary_v2({},'Top CPU is 80%.',obs)
    assert not summary_v2({},'Top CPU exceeds 80%.',obs)
    assert not summary_v2({},'CPU 29.8%, below the 80% high-CPU threshold.',obs)

def test_rule_does_not_change_raw_prediction():
    d={'status':'high_load','action_code':'inspect_memory'}
    assert mapped(d)['action_code']=='inspect_hardware'
    assert d['action_code']=='inspect_memory'
