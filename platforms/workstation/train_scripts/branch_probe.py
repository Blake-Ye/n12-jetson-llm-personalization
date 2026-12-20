"""Measure the next-token preference after a forced correct first tool on v6 conditional cases."""
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path
from eval_sft import _case_steps
from plan import expected_batches

def probe(model, rows, template, system, output, port=18172):
    args=["cuda/bin/llama-server","-m",model,"--host","127.0.0.1","--port",str(port),
          "-c","4096","-np","1","-ngl","99","-fa","on","-ctk","f16","-ctv","f16",
          "--cache-ram","0","--no-context-shift","--jinja","--reasoning-budget","0","-lv","4"]
    url=f"http://127.0.0.1:{port}"
    with output.with_suffix(".log").open("w") as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited")
                try:
                    with urllib.request.urlopen(url+"/props",timeout=3) as resp:
                        assert Path(json.load(resp)["model_path"]).resolve()==Path(model).resolve()
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server failed to start")
            with output.open("x") as f:
                for idx,row in enumerate(rows):
                    if row["query_type"]!="conditional":
                        continue
                    gold=expected_batches(row)
                    name,params=gold[0][0]
                    steps=_case_steps(row,idx,system)
                    next(steps)
                    turn="<tool_call>\n"+json.dumps(dict(name=name,arguments=params))+"\n</tool_call>"
                    msg=steps.send((turn,0,0,0))
                    prompt=template.render(messages=msg,tools=row["tools"],add_generation_prompt=True,enable_thinking=False)
                    payload=dict(prompt=prompt,n_predict=1,temperature=0,cache_prompt=True,n_probs=20,post_sampling_probs=False)
                    req=urllib.request.Request(url+"/completion",data=json.dumps(payload).encode(),
                                               headers={"Content-Type":"application/json"})
                    with urllib.request.urlopen(req,timeout=60) as resp:
                        data=json.load(resp)
                    tokens=data["completion_probabilities"][0]["top_logprobs"]
                    print(json.dumps(dict(case_id=row["case_id"],follow=len(gold)==2,
                        sha=hashlib.sha256(prompt.encode()).hexdigest(),output=data["content"],
                        top={v["token"]:v["logprob"] for v in tokens})),file=f,flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=30)
