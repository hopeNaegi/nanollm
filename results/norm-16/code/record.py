"""Use the archived script's exact setup, training step and sampler. Never write to the source project."""
import argparse, csv, datetime, hashlib, json, math, os, sys, time, types
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
def digest(b):
    return hashlib.sha256(b).hexdigest()

def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf-8')

def init(which):
    p = ROOT/'code'/which/'train_gpt2.py'
    py = p.read_text(encoding='utf-8')
    m = types.ModuleType('experiment_'+which)
    m.__file__ = str(p)
    sys.modules[m.__name__] = m
    exec(compile(py.split('os.makedirs(log_dir')[0],str(p),'exec'),vars(m))
    # Reuse the unchanged update and sampling statements; only the collectors are new.
    update = compile('if True:\n'+py.split('    # 单步前向、反向与参数更新\n')[1].split('    dt = time.time()')[0], 'original_step', 'exec')
    sample = compile('if True:\n    if True:\n'+py.split('    # 定期采样生成文本\n')[1].split('\n',1)[1].split('        for i in range(num_return_sequences):')[0], 'original_sample','exec')
    return m, update, sample

def move(batch, m):
    return tuple(t.to(m.device) for t in batch)

@torch.no_grad()
def score(m):
    m.model.eval()
    m.val_loader.reset()
    vals=[]
    for _ in range(m.val_loss_steps):
        x,y=move(m.val_loader.next_batch(),m)
        with m.ctx:
            loss=m.model(x,y)[1]
        vals.append(loss.item())
    return sum(vals)/len(vals)

def probe(m,step,writer):
    # Same first 16 x 256 held-out batch every time. No optimization or .grad accumulation.
    m.model.eval()
    m.val_loader.reset()
    x,y=move(m.val_loader.next_batch(),m)
    xs=[]
    def capture(module,args,out):
        if not xs: xs.append(args[0])
        xs.append(out)
    handles=[b.register_forward_hook(capture) for b in m.model.transformer.h]
    try:
        with m.ctx:
            loss=m.model(x,y)[1]
        gs=torch.autograd.grad(loss,xs)
    finally:
        for h in handles: h.remove()
    assert len(xs)==m.config.n_layer+1
    with torch.no_grad():
        for k,(a,g) in enumerate(zip(xs,gs)):
            a=a.float()
            rms=a.square().mean(-1).sqrt().mean().item()
            cos=ratio=''
            if k:
                prev=xs[k-1].float()
                cos=F.cosine_similarity(a,prev,dim=-1).mean().item()
                ratio=((a-prev).norm(dim=-1)/prev.norm(dim=-1).clamp_min(1e-12)).mean().item()
            writer.writerow([step,k,rms,cos,ratio,g.float().norm().item(),loss.item()])
    assert all(p.grad is None for p in m.model.parameters())

def csvfile(out,name,headers):
    f=(out/(name+'.csv')).open('w',encoding='utf8',newline='')
    w=csv.writer(f); w.writerow(headers.split())
    return f,w

def run(which,folder):
    out=folder/which
    out.mkdir(parents=True,exist_ok=False)
    start=datetime.datetime.now().astimezone()
    m,update,sample=init(which)
    model=m.model
    train_file,train=csvfile(out,'train','step loss lr parameter_grad_norm_before_clip elapsed_ms batch_offset')
    valid_file,valid=csvfile(out,'validation','completed_updates val_loss')
    diag_file,diag=csvfile(out,'layers','completed_updates layer rms cosine relative_change hidden_grad_l2 probe_loss')
    samples=(out/'samples.jsonl').open('w',encoding='utf8')
    log=(out/'log.txt').open('w',encoding='utf8')
    sha=hashlib.sha256()
    for name,v in model.state_dict().items():
        sha.update(name.encode());sha.update(v.detach().cpu().numpy().tobytes())
    cfg={n:getattr(m,n) for n in 'B T max_steps seed warmup_steps max_lr min_lr save_interval eval_interval val_loss_steps prompt total_params device use_bf16'.split()}
    cfg.update(model=asdict(m.config),norm=which,final_ln=True,optimizer='AdamW',betas=[.9,.95],weight_decay=.1,
        gradient_clipping=1.,fused=m.optimizer.defaults.get('fused'),initial_sha256=sha.hexdigest(),start=start.isoformat(),
        torch=str(torch.__version__),python=sys.version,tiktoken=m.tiktoken.__version__,cuda=torch.version.cuda,
        hardware=torch.cuda.get_device_name() if m.device=='cuda' else 'cpu',
        float32_matmul_precision=torch.get_float32_matmul_precision(),input_sha256=digest(Path(m.data_path).read_bytes()),
        source_sha256=digest(Path(m.__file__).read_bytes()),train_tokens=len(m.train_tokens),val_tokens=len(m.val_tokens),
        validation_positions=m.val_loss_steps*m.B*m.T,tokenizer=m.enc.name,token_ids_sha256=digest(m.all_tokens.numpy().tobytes()),
        prompt_ids=m.enc.encode(m.prompt),sample_seed=42,top_k=50,max_length=64,split='contiguous 90/10')
    dump(out/'config.json',cfg)
    seq=m.train_tokens[:13].tolist()
    dump(out/'example.json',dict(text=m.enc.decode(seq),inputs=seq[:-1],targets=seq[1:],pieces=[m.enc.decode([i]) for i in seq]))
    for step in range(m.max_steps+1):
        m.step=step
        if step%m.eval_interval==0 or step>=m.max_steps-1:
            m.optimizer.zero_grad(set_to_none=True)
            value=score(m)
            valid.writerow([step,value])
            if step<m.max_steps: print(f'{step} val {value:.4f}',file=log)
            probe(m,step,diag)
            print(f'{which}  updates={step:4d}  val={value:.6f}',flush=True)
            if step in {m.save_interval,m.max_steps-1,m.max_steps}:
                path=out/f'model_{step:05d}.pt'
                torch.save({'model':model.state_dict(),'config':asdict(m.config),'norm':which,'step':step,'val_loss':value},path)
            if step>0:
                exec(sample,vars(m))
                records=[dict(completed_updates=step,idx=i,text=m.enc.decode(ids),token_ids=ids) for i,ids in enumerate(m.xgen.tolist())]
                for rec in records:print(json.dumps(rec,ensure_ascii=False),file=samples)
            for f in [diag_file,train_file,valid_file,samples,log]:f.flush()
        if step==m.max_steps:break
        off=m.train_loader.current_position
        t=time.perf_counter()
        exec(update,vars(m))
        ms=(time.perf_counter()-t)*1000
        l,n=m.loss.item(),m.norm.item()
        assert math.isfinite(l) and math.isfinite(n)
        train.writerow([step,l,m.lr,n,ms,off])
        print(f'{step} train {l:.4f}',file=log)
        if step%25==24:train_file.flush()
    for f in [diag_file,train_file,valid_file,samples,log]:f.close()
    saved=torch.load(path,map_location='cpu',weights_only=True)
    assert saved['norm']==which and saved['step']==m.max_steps
    model.load_state_dict(saved['model'],strict=True)
    reval=score(m)
    assert abs(value-reval)<1e-5
    exec(sample,vars(m))
    assert m.xgen.tolist()==[r['token_ids'] for r in records]
    cfg.update(end=datetime.datetime.now().astimezone().isoformat(),reload_val_loss=reval,sample_reload_matched=True)
    dump(out/'config.json',cfg)
    print(which,'reload OK',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('norm',choices=['pre','post'])
    parser.add_argument('--out',type=Path,default=ROOT/'runs')
    args=parser.parse_args()
    run(args.norm,args.out)
