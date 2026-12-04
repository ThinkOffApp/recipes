import json,sys,urllib.request
P=["What is 17 times 23? Answer briefly.","Explain in three sentences why the sky is blue.","Write a Python function that returns the n-th Fibonacci number, with a short docstring.","List the first eight prime numbers and their sum.","Translate to Finnish: The printing press changed how knowledge spread across Europe."]
out=[]
for p in P:
    b=json.dumps({"model":"qwen4-mia-35b","messages":[{"role":"user","content":p}],"max_tokens":220,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    r=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8768/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=300).read())
    out.append(r["choices"][0]["message"]["content"])
json.dump(out,open(sys.argv[1],"w"),ensure_ascii=False,indent=1)
