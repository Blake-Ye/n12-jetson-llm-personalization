"""Watch the isolated llama.cpp server from initial load through its first health check."""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from guard import check, snapshot

def main():
    pid=int(sys.argv[1])
    initial=json.loads(Path(sys.argv[2]).read_text())
    print(json.dumps(initial),flush=True)
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        # Signal 0 checks that the server is still alive while the weights load.
        os.kill(pid,0)
        point=snapshot()
        print(json.dumps(point),flush=True)
        check(point,initial)
        try:
            with urllib.request.urlopen('http://127.0.0.1:18081/health',timeout=.35) as resp:
                if json.load(resp).get('status')=='ok':
                    return
        except OSError:
            pass
        time.sleep(.25)
    raise TimeoutError('model load')

if __name__=='__main__':
    main()
