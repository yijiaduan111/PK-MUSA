from pathlib import Path
import hashlib,json,traceback,subprocess
import torch,torch_musa
import torch.nn.functional as F
from torch_musa import profiler as mp
ROOT=Path(__file__).resolve().parent
report={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'torch':torch.__version__,'torch_musa':torch_musa.__version__,'semantics':[]}
def record(name,values):report['semantics'].append(dict(name=name,passed=True,**values))
def main():
    source_dir=ROOT/'installed/docstrings';source_dir.mkdir(parents=True,exist_ok=True)
    docs={'torch-sum':torch.sum.__doc__,'tensor-expand':torch.Tensor.expand.__doc__,
          'torch-var':torch.var.__doc__,'functional-softmax':F.softmax.__doc__,
          'functional-layernorm':F.layer_norm.__doc__, 'tensor-data-ptr':torch.Tensor.data_ptr.__doc__}
    for name,text in docs.items():(source_dir/(name+'.txt')).write_text(text,encoding='utf-8')
    x=torch.arange(120,dtype=torch.float32).reshape(2,3,4,5)
    for device in ['cpu','musa']:
        dx=x.to(device)
        channel=torch.arange(3,dtype=torch.float32).reshape(3,1,1).to(device)
        out=dx+channel
        torch.testing.assert_close(out.cpu(),x+torch.arange(3).reshape(3,1,1))
        record('channel_broadcast_'+device,{'shape':list(out.shape)})
        try:dx+torch.ones(3,device=device)
        except RuntimeError:record('trailing_dimension_mismatch_'+device,{})
        else:raise AssertionError('broadcast mismatch should be rejected')
        view=dx.transpose(1,3)
        assert not view.is_contiguous()
        torch.testing.assert_close(view.contiguous().cpu(),x.transpose(1,3).contiguous())
        record('noncontiguous_transpose_'+device,{'stride':list(view.stride())})
        expanded=torch.ones(1,3,1,1,device=device).expand(2,3,4,5)
        assert expanded.stride()[0]==0 and expanded.stride()[2]==0
        record('expanded_zero_stride_'+device,{'stride':list(expanded.stride())})
        out=dx.sum((1,3),keepdim=True)
        assert list(out.shape)==[2,1,4,1]
        torch.testing.assert_close(out.cpu(),x.sum((1,3),keepdim=True))
        record('keepdim_reduction_'+device,{'shape':list(out.shape)})
        iv=torch.arange(7,dtype=torch.int32,device=device)
        total=iv.sum();assert total.dtype==torch.int64 and total.item()==21
        record('integer_sum_dtype_'+device,{'dtype':str(total.dtype)})
        v=torch.tensor([[1000.,1001.,999.]],device=device)
        out=F.softmax(v,dim=-1)
        torch.testing.assert_close(out.cpu(),F.softmax(v.cpu(),dim=-1))
        assert torch.isfinite(out).all().item()
        record('large_finite_softmax_'+device,{})
        special=F.softmax(torch.tensor([[-float('inf'),-float('inf')]],device=device),dim=-1)
        assert torch.isnan(special).all().item()
        record('all_negative_inf_softmax_'+device,{'all_nan':True})
    try:
        # Pre-initialize the device to keep initialization out of the trace.
        y=torch.ones(128,device='musa'); y=y+1;torch.musa.synchronize()
        report['profiler']={'supported_activities':[str(a) for a in mp.supported_activities()]}
        with mp.profile(activities=[mp.ProfilerActivity.CPU,mp.ProfilerActivity.MUSA],record_shapes=True) as prof:
            y=y+1
            torch.musa.synchronize()
        trace=ROOT/'profiler_trace.json';prof.export_chrome_trace(str(trace))
        events=json.loads(trace.read_text()).get('traceEvents',[])
        counts={}
        for e in events:
            cat=e.get('cat','');counts[cat]=counts.get(cat,0)+1
        report['profiler'].update(status='recorded',trace_categories=counts,
                                  table=prof.key_averages().table(row_limit=8))
    except Exception:
        report['profiler']=dict(status='unavailable',exception=traceback.format_exc())
    report['status']='passed'
    (ROOT/'semantics_profiler.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
