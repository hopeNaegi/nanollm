"""Verify six checkpoints and evaluate one-block omissions."""
import csv, json, sys
from pathlib import Path
import torch
from record import ROOT, init, score, dump, probe

def main():
    table=[]
    bypass=[]
    for mode in ['pre','post']:
        m,_,sample=init(mode)
        scope=ROOT/'runs'/mode
        diagnostics=list(csv.DictReader((scope/'layers.csv').open()))
        recorded=[json.loads(s) for s in (scope/'samples.jsonl').read_text(encoding='utf8').splitlines()]
        for step in (500,999,1000):
            pt=torch.load(scope/f'model_{step:05d}.pt',weights_only=True,map_location='cpu')
            assert pt['norm']==mode and pt['step']==step
            m.model.load_state_dict(pt['model'])
            v=score(m)
            assert abs(v-pt['val_loss'])<1e-5
            exec(sample,vars(m))
            expected=[s['token_ids'] for s in recorded if s['completed_updates']==step]
            same=m.xgen.tolist()==expected
            assert same
            table.append(dict(run='runs/'+mode,step=step,loss=pt['val_loss'],reload=v,samples_match=same))
            print(table[-1])
            if step==1000:
                # Read-only test: replace one whole block's output by its input; update no parameters.
                for j,block in enumerate(m.model.transformer.h,1):
                    h=block.register_forward_hook(lambda mod,args,out: args[0])
                    try: without=score(m)
                    finally: h.remove()
                    bypass.append([mode,j,v,without,without-v])
                assert abs(score(m)-v)<1.e-5
    tables = ROOT / 'tables'
    tables.mkdir(exist_ok=True)
    dump(tables/'checkpoints_verified.json',table)
    with (tables/'bypass.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['norm','block','original_loss','bypass_loss','loss_increase'])
        w.writerows(bypass)

if __name__=='__main__':main()
