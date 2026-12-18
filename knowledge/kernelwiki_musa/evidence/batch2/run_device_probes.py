from pathlib import Path
import hashlib,json,subprocess,time
ROOT=Path(__file__).resolve().parent
def invoke(args,timeout):
    start=time.monotonic()
    try:
        r=subprocess.run(args,cwd=ROOT,text=True,capture_output=True,timeout=timeout)
        return dict(command=args,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,seconds=time.monotonic()-start)
    except subprocess.TimeoutExpired:
        return dict(command=args,timeout=True,seconds=time.monotonic()-start)
results={}
for source,extras,modes in [('matrix_probe.mu',['-lmublas'],['blas','wmma']),('memory_probe.mu',[],[''])]:
    exe=ROOT/source.replace('.mu','')
    build=invoke(['/usr/local/musa/bin/mcc',str(ROOT/source),'--offload-arch=mp_22','-O2','-lmusart',*extras,'-o',str(exe)],90)
    record={'source_sha256':hashlib.sha256((ROOT/source).read_bytes()).hexdigest(),'build':build,'runs':{}}
    if build.get('returncode')==0:
        for mode in modes:
            record['runs'][mode or 'default']=invoke([str(exe)]+([mode] if mode else []),25)
    results[source]=record
    (ROOT/'device_probes.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({source:record},indent=2),flush=True)
