"""Runs on pod loopback with the image's Python standard library."""
import concurrent.futures as cf
import json, os, re, signal, subprocess, sys, threading, time, uuid
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

URL = "http://127.0.0.1:8080"
from config import RUN, ENV, T, check, settings
MODEL = T["alias"]
MARK = RUN/"ready"
def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def stamp():
    return os.environ['K8S_UID']+'-'+Path('/proc/1/stat').read_text().rsplit(')',1)[1].split()[19]+'-'+os.environ['DS41H_PROFILE']

def http(path, data=None, timeout=5):
    req = Request(URL+path, None if data is None else json.dumps(data).encode(),
                  headers={"Content-Type":"application/json"})
    return build_opener(ProxyHandler({})).open(req, timeout=timeout)

def stats():
    with http('/metrics') as f: data=f.read().decode()
    result={}
    for line in data.splitlines():
        m=re.match(r'^vllm:(generation_tokens_total|prompt_tokens_total|num_requests_running|num_requests_waiting|prefix_cache_hits_total|request_success_total)(?:\{.*?\})?\s+(\S+)',line)
        if m: result[m[1]]=result.get(m[1],0)+float(m[2])
    return result

def snapshot():
    comp=[]
    for p in Path('/proc').glob('[0-9]*/comm'):
        try:
            name=p.read_text().strip()
            if name in ('nvcc','cicc','ptxas','cc1plus','ninja','nvlink','fatbinary'):
                comp.append([name,int(p.parent.name),int((p.parent/'stat').read_text().rsplit(')',1)[1].split()[11])])
        except (OSError,ValueError,IndexError): pass
    try: met=stats()
    except Exception as e: met={'error':str(e)}
    try:
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,power.draw,memory.used','--format=csv,noheader,nounits'],timeout=6,text=True).splitlines()
    except Exception as e: gpu=[str(e)]
    print(json.dumps(dict(utc=time.strftime('%FT%TZ',time.gmtime()),pid1=stamp(),metrics=met,compiler_pid_ticks=comp,gpu_index_util_W_MiB=gpu)),flush=True)

def chat(messages, limit=256, timeout=300, **opts):
    opts.setdefault('chat_template_kwargs',{'thinking':False})
    payload=dict(model=MODEL,messages=messages,temperature=0,max_tokens=limit,**opts)
    with http('/v1/chat/completions',payload,timeout) as f:
        if opts.get('stream'):
            text=''; done=False; finish=False
            for line in f:
                if not line.startswith(b'data:'): continue
                raw=line[5:].strip()
                if raw==b'[DONE]': done=True; break
                for c in json.loads(raw)['choices']:
                    text+=c.get('delta',{}).get('content') or ''
                    finish |= c.get('finish_reason') in ('stop','length')
            require(done and finish and text.strip(),'empty or truncated SSE stream')
            return text
        body=json.load(f)
    choice=body['choices'][0]
    require(choice.get('finish_reason') in ('stop','length','tool_calls'),'unfinished response')
    require(body['usage']['completion_tokens']>0,'zero completion_tokens')
    obj=choice['message']
    require((obj.get('content') or '').strip() or (opts.get('tools') and obj.get('tool_calls')), 'empty assistant message')
    return obj,body['usage']

def user(prompt): return [{'role':'user','content':prompt}]
def say(*x): print(*x,flush=True)

def batch(n, tag, text, limit, timeout):
    barrier=threading.Barrier(n,timeout=15)
    def run(i):
        prompt=f'{tag} example {i}. '+text
        barrier.wait()
        return chat(user(prompt),limit,timeout)[1]['completion_tokens']
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        result=list(ex.map(run,range(n)))
    say(tag,'concurrency',n,'completion tokens',result)

def tools_test():
    schema=[dict(type='function',function=dict(name='read_code',description='Look up a station code.',
        parameters={'type':'object','required':['station'],'properties':{'station':{'type':'string','enum':['A','B']}}}))]
    msgs=user('Use read_code twice in parallel, for station A and station B in one turn. Then report both returned codes exactly.')
    m,_=chat(msgs,768,tools=schema,tool_choice='auto',parallel_tool_calls=True)
    calls=m.get('tool_calls',[])
    require(len(calls)==2 and len({c['id'] for c in calls})==2,'missing two distinct tool calls')
    msgs.append(m)
    codes={'A':'R451','B':'L872'}
    seen=set()
    for c in calls:
        fn=c['function']; station=json.loads(fn['arguments'])['station']
        require(fn['name']=='read_code' and station in codes and station not in seen,'wrong tool request')
        seen.add(station)
        msgs.append(dict(role='tool',tool_call_id=c['id'],content=codes[station]))
    response,_=chat(msgs,512,tools=schema,tool_choice='auto')
    require(all(x in (response.get('content') or '') for x in codes.values()),'invalid tool continuation')
    say('parallel calls and continuation passed')

def run(warm, sweep=True):
    start=stamp()
    signal.alarm(7200 if warm else 600)
    with http('/v1/models') as f: require(MODEL in [v['id'] for v in json.load(f)['data']], 'served model ID mismatch')
    before=stats()
    say('before',before,'pid1',start)
    for i in (1,2):
        m,u=chat(user(f'Reply with only the integer result of {i}+2.'),256,2100 if warm else 240)
        require(re.search(r'\b'+str(i+2)+r'\b',m['content']),'incorrect canary arithmetic')
        say('single',i,u['completion_tokens'])
    if warm and sweep:
        batch(3,'small','List numbers one through forty in order. Output just the numbers.',128,1200)
        task='Write all integers from 1 to 500 separated by commas, without omissions or summaries. Begin immediately.'
        batch(12,'sweep',task,640,1800)
        batch(5,'finish',task,384,1200)
        batch(2,'tail',task,384,900)
    base=''.join(f'Record {i} is a blue square on the shelf.\n' for i in range(1000))
    hits=[]
    for v in ['LIME','PINE']:
        m,u=chat(user(base+'\nReply with the single word '+v+'.'),256,900 if warm else 180)
        require(v in m['content'].upper(),'prefix response mismatch')
        hits.append((u.get('prompt_tokens_details') or {}).get('cached_tokens'))
    say('prefix cached tokens',hits)
    if warm:
        t=time.monotonic()
        last=stats()['generation_tokens_total']
        for i in range(6):
            def one(j):
                return chat(user(base+f'\nReport the number {1000+i*3+j} in words.'),192,240)[1]['completion_tokens']
            with cf.ThreadPoolExecutor(3) as pool: say('shared-prefix',i,list(pool.map(one,range(3))))
            vals=stats()
            say('progress',vals)
            if i==5: require(vals['generation_tokens_total']>last, 'prefix window stalled')
            snapshot()
            if i<5: time.sleep(12)
        say('prefix interval s',round(time.monotonic()-t,2))
    chat(user('Reply with one word, HELLO.'),256,180,stream=True)
    say('stream passed')
    if warm:
        msg,_=chat(user('Compute 31 times 13. Give only the result.'),1024,300,chat_template_kwargs={'thinking':True})
        require('403' in msg['content'] and (msg.get('reasoning') or msg.get('reasoning_content')), 'reasoning path unverified')
        tools_test()
    after=stats()
    say('after',after)
    require(after['generation_tokens_total']>before['generation_tokens_total'],'no generation counter progress')
    if warm:
        require((hits[1] or 0)>0 or after.get('prefix_cache_hits_total',0)>before.get('prefix_cache_hits_total',0),'prefix reuse not evidenced')
    require(stamp()==start,'process restarted')
    say('PASS_PID1',start)

def evidence(text,profile,strict=True):
    rules={'precreation':r'ENG_DECODE_PRECREATE done.*? [1-9]\d* decode buckets \[[^\]]+\], [1-9]\d* graphs','mixed views':r'ENG_MIX_PRECREATE: \d+ views created','deferred capture':r'ENG_PRECAP_DEFER: precapture done',
           'native transition':r'native-done transition','native decode':r"'native': [1-9]\d*|nd EVPROF window [1-9]",
           'mixed':r"'mixed_native': [1-9]\d*|mixed_ms=[1-9]|mixed_ms=0\.[0-9]*[1-9]",
           'C1 capture':r'c1m_precapture: captured .*failed 0'}
    if strict:
        rules['native mixed']=r"'mixed_native': [1-9]\d*"
        rules['copy coverage']=(r'nd: native decode page copies:' if T['profiles'][profile]['ND_DECODE_COPIES']=='1'
            else r"core2b decode refusal \(first\): page copies|'page copies': [1-9]\d*")
    problems=[key for key,pat in rules.items() if not re.search(pat,text)]
    bad=['ENG_DECODE_PRECREATE GAVE UP','ENG_PRECAP_DEFER GAVE UP','nd precapture FAILED','bucket 4 not created yet',
         'bucket 8 not created yet','ENGINE_CORE_DEAD','c1m_precapture: no adapter','ENG_MIX_PRECREATE FAILED']
    if T['profiles'][profile]['ND_DECODE_COPIES']=='0':bad.append('nd: native decode page copies:')
    if re.search(r'c1m_precapture: .*failed [1-9]',text):problems.append('C1 failure')
    if not any(int(a)+int(b)==8 for a,b in re.findall(r'c1m_precapture: captured (\d+) .*?skipped (\d+), failed 0',text)):
        problems.append('verify four owners for each of two C1 lanes')
    if not any(set(map(str,T['decode_buckets'])) <= set(re.findall(r'\d+',raw)) for raw in re.findall(r'decode buckets \[([^\]]+)\]',text)):
        problems.append('missing configured decode states')
    return problems+[x for x in bad if x in text]
def record(path):
    tmp=RUN/('temp-'+uuid.uuid4().hex)
    tmp.write_text(stamp());os.replace(tmp,path)
def valid(path):
    return path.is_file() and path.read_text()==stamp()
def healthy():
    with http('/health',timeout=2) as f:require(f.status==200,'unhealthy')
def effective():
    profile=os.environ['DS41H_PROFILE']
    require((RUN/'argv-ok').read_text()=='1','argv normalization not observed at PID 1')
    wanted={**settings(profile),**T['must_resolve']}
    env=dict(entry.split('=',1) for entry in Path('/proc/1/environ').read_bytes().decode(errors='replace').split('\0') if '=' in entry)
    diff={k:[v,env.get(k)] for k,v in wanted.items() if env.get(k)!=v}
    say('resolved',json.dumps({k:env.get(k) for k in wanted},sort_keys=True))
    require(not diff,'effective environment mismatch '+str(diff))
    require(f"ND_DECODE_COPIES={wanted['ND_DECODE_COPIES']}" in ENV.read_text(),'wrong switches')
def review(strict):
    profile=os.environ['DS41H_PROFILE']
    return evidence((RUN/'evidence').read_text(errors='replace'),profile,strict)
def main(mode):
    if mode=='probe':
        if not valid(MARK) or (RUN/'fail').exists():sys.exit(1)
        healthy();return
    if mode=='inspect':snapshot();return
    if mode=='hold':MARK.unlink(missing_ok=True);return
    if mode=='review':
        effective();problems=review(True);say('open checks',problems)
        require(valid(RUN/'passed') and not problems and not (RUN/'fail').exists(),'incomplete execution evidence');return
    if mode=='release':
        healthy();effective()
        require(valid(RUN/'passed') and not (RUN/'fail').exists(),'missing successful current boot')
        problems=review(True)
        require(not problems,'missing execution evidence '+str(problems))
        record(MARK);say('ready',stamp());return
    require(mode=='warm','unknown command')
    try:
        t=time.monotonic()+7200
        while True:
            try:healthy();break
            except Exception:
                require(time.monotonic()<t,'listener wait expired')
                time.sleep(5)
        effective()
        run(True)
        time.sleep(25)
        problems=review(False)
        require(not problems,'warm-up evidence '+str(problems))
        record(RUN/'passed')
        say('warm-up passed, release checks',review(True))
        if os.environ.get('DS41H_APPROVED_BOOT')=='1' and not review(True):record(MARK)
    except BaseException as exc:
        (RUN/'fail').write_text(str(exc)[:500]);raise
if __name__=='__main__':main(sys.argv[1])
