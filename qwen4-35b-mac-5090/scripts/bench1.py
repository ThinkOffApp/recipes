import json,sys,time,urllib.request,threading
MODEL=sys.argv[1]; N=int(sys.argv[2]); STREAMS=int(sys.argv[3]); OUT=sys.argv[4]
PROMPTS=["Write a detailed essay about the history of the printing press and its effect on European society.",
"Write a detailed essay about how the steam engine changed work and cities in the nineteenth century.",
"Write a detailed essay about the history of maps and navigation at sea.",
"Write a detailed essay about how electricity changed everyday life in the twentieth century."]
def run(prompt,res,i):
    b=json.dumps({"model":MODEL,"messages":[{"role":"user","content":prompt}],"max_tokens":N,"temperature":0.7,"top_k":20,"stream":True,"stream_options":{"include_usage":True}}).encode()
    r=urllib.request.Request("http://127.0.0.1:8768/v1/chat/completions",b,{"Content-Type":"application/json"})
    t0=time.time();t1=None;txt="";think="";usage=None
    for line in urllib.request.urlopen(r,timeout=900):
        line=line.decode().strip()
        if not line.startswith("data: ") or line=="data: [DONE]":continue
        d=json.loads(line[6:])
        if d.get("usage"):usage=d["usage"]
        for c in d.get("choices",[]):
            dl=c.get("delta",{});s=(dl.get("content") or "");rs=(dl.get("reasoning_content") or "")
            if (s or rs) and t1 is None:t1=time.time()
            txt+=s;think+=rs
    t2=time.time();ct=(usage or {}).get("completion_tokens") or 0
    res[i]=dict(ttft=round(t1-t0,3),total=round(t2-t0,2),tokens=ct,tok_s=round(ct/(t2-t0),1),tok_s_after_first=round(ct/(t2-t1),1),think_head=think[:200],text_head=txt[:200],text_tail=(think+txt)[-200:])
res=[None]*STREAMS
ths=[threading.Thread(target=run,args=(PROMPTS[i%4],res,i)) for i in range(STREAMS)]
t=time.time();[x.start() for x in ths];[x.join() for x in ths];wall=time.time()-t
agg=round(sum(r["tokens"] for r in res)/wall,1)
rec=dict(streams=STREAMS,max_tokens=N,wall=round(wall,2),aggregate_tok_s=agg,runs=res)
open(OUT,"a").write(json.dumps(rec)+"\n")
print(STREAMS,"streams aggregate",agg,[ (r["tok_s"],r["ttft"]) for r in res])
