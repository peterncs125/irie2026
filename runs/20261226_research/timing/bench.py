"""Standard rewrite, single request, test 001-010, warm up once."""
import json, os, time, sys, subprocess as sp, urllib.request, statistics
from pathlib import Path
import tempfile
def gpu(pid):
    q=sp.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    return [int(line.split(',')[1]) for line in q.splitlines() if line.split(',')[0].strip()==str(pid)]
def bench(name,call,pid,load):
    out=[]
    for i,(qid,p) in enumerate([next(iter(prompts.items())),*prompts.items()]):
        t=time.perf_counter()
        tokens=call(p)
        s=time.perf_counter()-t
        mem=gpu(pid)
        assert mem
        row=dict(id=qid,s=s,mib=mem,tokens=tokens)
        if i:out.append(row)
        print(name,i,round(s,3),mem,tokens,file=sys.stderr,flush=True)
    print(json.dumps(dict(model=name,load=load,rows=out,mean=statistics.mean(r["s"] for r in out))),flush=True)
def run(name):
    start=time.perf_counter()
    if name=='7b':
        from src.task1.query.llm import generate, load_chat_model
        tok,model=load_chat_model("Qwen/Qwen2.5-7B-Instruct")
        def call(p):
            text=generate(tok,model,[p],200)[0]
            assert text.strip()
            return None
        bench(name,call,os.getpid(),time.perf_counter()-start)
        return
    models={'lab':('qwen4-35b-a3b-q8_0','Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf'),
        'dense':('qwen3.8-27b-q8_0','Qwen3.8-27B-Q8_0.gguf'),
        'glimmer':('muse-glimmer-1.5-30b-q8_0','Muse-Glimmer-1.5-30B-Q8_0.gguf')}
    alias,path=models[name]
    path=os.environ.get(name.upper()+'_GGUF',path)
    assert Path(path).exists(),path
    assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
    g=name=='glimmer'
    cmd=[os.environ.get('LLAMA_SERVER','llama-server'),'--host','127.0.0.1','--port','18962','-m',path,'--alias',alias,'-ngl','all','--split-mode','layer','--tensor-split','1,1','--parallel','12','--ctx-size','32768','--flash-attn','on','--jinja']
    cmd+=(['--reasoning-budget','0'] if g else ['--reasoning','off'])
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryFile() as log:
        key=Path(d)/'key'
        key.write_text(os.urandom(24).hex())
        headers={'Authorization':'Bearer '+key.read_text(),'Content-Type':'application/json'}
        proc=sp.Popen(cmd+['--api-key-file',str(key)],stdout=log,stderr=log)
        def api(route,obj=None):
            req=urllib.request.Request('http://127.0.0.1:18962/'+route,headers=headers,data=json.dumps(obj).encode() if obj else None)
            with urllib.request.urlopen(req,timeout=120) as f:return json.load(f)
        def call(p):
            body=dict(model=alias,messages=[dict(role='user',content=p)],temperature=0,max_tokens=1024 if g else 200,chat_template_kwargs={'reasoning_effort':'low'} if g else {'enable_thinking':False})
            a=api('v1/chat/completions',body)
            row=a['choices'][0]
            assert row['message']['content'].strip() and row['finish_reason']!='length'
            return a['usage']['completion_tokens']
        try:
            while time.perf_counter()-start<300:
                if proc.poll() is not None:raise RuntimeError('server exited')
                try:
                    if api('health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.5)
            else:raise TimeoutError()
            bench(name,call,proc.pid,time.perf_counter()-start)
        except Exception:
            log.seek(0)
            print(log.read().decode(errors='replace')[-1100:],file=sys.stderr)
            raise
        finally:
            proc.terminate()
            proc.wait(timeout=40)
            time.sleep(1)
if __name__=='__main__':
    if sys.argv[1:]==['prepare']:
        from src.task1 import data
        from src.task1.query.rewrite import PROMPT,MAX_CAPTIONS
        print(json.dumps({r.query_id:PROMPT.format(title=r.title,query=r.query,max_captions=MAX_CAPTIONS)
                          for r in data.load_queries('test').head(10).itertuples()}))
        sys.exit()
    prompts=json.load(open(sys.argv[1]))
    for name in sys.argv[2:]:run(name)
