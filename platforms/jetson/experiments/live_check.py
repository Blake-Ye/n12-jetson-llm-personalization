"""Bounded local fixtures. No configuration changes and no external services."""
import hashlib, http.server, json, os, random, socket, subprocess, sys, threading, time, urllib.request
from pathlib import Path
from contextlib import contextmanager
from replay import measured, power_reader
from n12_agent.agent import run_diagnostic
from n12_agent.backends import build_model
from n12_agent.telemetry import JetsonTelemetry

def proc_cpu_pct(pid,window=1.0):
    def ticks():
        raw=Path(f'/proc/{pid}/stat').read_text()
        # Skip the parenthesized process name before reading user and system CPU ticks.
        f=raw[raw.rfind(')')+2:].split()
        return int(f[11])+int(f[12])
    t0,c0=time.monotonic(),ticks()
    time.sleep(window)
    t1,c1=time.monotonic(),ticks()
    return 100.0*(c1-c0)/(os.sysconf('SC_CLK_TCK')*(t1-t0))

class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self,*args):
        pass

# Create a temporary local target for one trial and release it even if the diagnosis fails.
@contextmanager
def fixture(kind):
    child=None
    server=None
    bound=None
    try:
        if kind=='healthy':
            server=http.server.HTTPServer(('127.0.0.1',0),Health)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            sensor=JetsonTelemetry(health_port=server.server_port)
        elif kind=='down':
            # Non-listening socket reserves the port and gives an actual connection refusal.
            bound=socket.socket()
            bound.bind(('127.0.0.1',0))
            sensor=JetsonTelemetry(health_port=bound.getsockname()[1])
        else:
            cmd={'cpu':[sys.executable,'-c','import time\nend=time.monotonic()+25\nwhile time.monotonic()<end: pass'],
                 'rss':[sys.executable,'-c','import time\nb=[]\nfor i in range(72): b.append(bytearray(2**20)); time.sleep(.25)'],
                 'gpu':['outputs/closure/load_probe']}[kind] if kind!='idle_gpu' else None
            if cmd:
                child=subprocess.Popen(cmd)
            sensor=JetsonTelemetry(pid=child.pid if child else None)
        time.sleep(3.0 if kind=='cpu' else 1.5)
        if child and child.poll() is not None:
            raise RuntimeError('fixture failed')
        yield sensor,child
    finally:
        if child:
            if child.poll() is None:
                child.terminate()
            child.wait()
        if bound:
            bound.close()
        if server:
            server.shutdown()
            server.server_close()

# Pair each stimulus with its probe and expected status. Idle and loaded GPU trials use identical wording.
Q={'cpu':('get_top_processes','Show the top 5 processes by CPU usage and diagnose the CPU load.','high_load'),
   'gpu':('get_gpu_and_power','Check GPU utilization and power now.','high_load'),
   'rss':('get_process_memory_history','Check the monitored process RSS over 5 samples for memory growth.','memory_growth'),
   'healthy':('get_service_health','Check the local HTTP service health.','healthy'),
   'down':('get_service_health','Check the local HTTP service health.','service_unresponsive')}
Q['idle_gpu']=(*Q['gpu'][:2],'healthy')

def main():
    model,name=build_model('local',model_name=os.environ.get('ALIAS','Qwen3-1.7B'),local_port=18081)
    with urllib.request.urlopen('http://127.0.0.1:18081/props') as f:
        model_path=Path(json.load(f)['model_path'])
    with model_path.open('rb') as stream:
        sha=hashlib.file_digest(stream,'sha256').hexdigest()
    read=power_reader()
    rng=random.Random(312)
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('outputs/closure/live.jsonl')
    with out.open('x') as log:
        # Shuffle the six conditions within each repetition to vary their position in the run.
        for run in range(5):
            for kind in rng.sample(list(Q),len(Q)):
                tool,question,gold=Q[kind]
                time.sleep(3)
                with fixture(kind) as (sensor,child):
                    def baseline():
                        d=getattr(sensor,tool)()
                        if kind=='cpu':
                            # Require sustained load on one core across all three control windows.
                            windows=[round(proc_cpu_pct(child.pid),2) for _ in range(3)]
                            return dict(data=d,pid=child.pid,cpu_windows=windows,proc_stat_cpu_percent=min(windows))
                        if kind!='rss':time.sleep(1)
                        return dict(data=d)
                    # Check the fixture before inference can affect the GPU reading.
                    before=measured(read,baseline)
                    def query():
                        rec=run_diagnostic(question,model,name,sensor,profile='base',
                                           cache_mode='prefix',max_retries=0)
                        return rec.model_dump(mode='json',include={'question','outcome','diagnosis','observations','failure','tool_calls','cache_mode','elapsed_ms'})
                    result=measured(read,query)
                    data=before['data']
                    if kind=='cpu':
                        valid=before['proc_stat_cpu_percent']>=80.0
                    elif kind=='rss':
                        seq=data['rss_kib']
                        valid=seq[-1]>=1.15*seq[0] and all(b>a for a,b in zip(seq,seq[1:]))
                    elif kind in ('gpu','idle_gpu'):
                        valid=(data['gpu_load_percent']>=80)==(kind=='gpu')
                    else:
                        valid=data['state']==('responding' if kind=='healthy' else 'unavailable')
                    valid=valid and (not child or child.poll() is None)
                    # Record diagnosis and fixture validity separately so invalid trials remain auditable.
                    observed=[o for o in result['observations'] if o['tool']==tool and o['ok']]
                    hit=bool(observed and (result['diagnosis'] or {}).get('status')==gold)
                    print(json.dumps(dict(run=run,kind=kind,expected=gold,fixture_ok=valid,hit=hit,
                                          model_sha256=sha,control=before,agent=result)),file=log,flush=True)
                    print(run,kind,valid,hit,flush=True)
if __name__=='__main__':main()
