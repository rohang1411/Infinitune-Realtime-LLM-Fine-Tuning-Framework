"""Build the small data file behind the design mock-up from committed results. Reads files only; invents nothing."""
import json, glob, statistics as st, sys, collections
root, bundle, out = sys.argv[1:4]
L=[json.loads(l) for l in open(root+'/reports/ledger/runs.jsonl')]
B=json.load(open(bundle)); T={k:v['rows'] for k,v in B['tables'].items()}
KEYS={'imdb':'accuracy','e2e':'rouge_l','gsm8k':'accuracy','alpaca':'heldout_loss'}
D={'tasks':{}}
def met(m,k):
    x=(m or {}).get(k) or {}; v=x.get('value'); ci=x.get('ci95') or [None,None]
    return None if v is None else [round(v,4)]+[None if c is None else round(max(c,0),4) for c in ci]
for r in L:
    if r.get('quick') or not r.get('config'): continue
    t=r['task']; pm=r['primary_metric'].replace('neg_loss','heldout_loss'); c=r['config']; ov=r.get('overrides') or {}
    d=D['tasks'].setdefault(t,{'metric':pm,'runs':[],'n':r['n_eval_rows'],'eval_sha':c['eval_rows_sha'],'model':r['model']})
    ev={}
    try:
        P=[json.loads(l) for l in open(f"{root}/reports/ledger/artifacts/{r['entry_id']}/telemetry/predictions.jsonl")]
    except FileNotFoundError: P=None
    run={'id':r['entry_id'],'seed':r['seed'],'cfg':', '.join(f'{k}={v}' for k,v in ov.items() if k!='seed') or 'default','config':{k:c[k] for k in ('lora_r','lora_alpha','learning_rate','max_steps','batch_size','grad_accum','label_masking','few_shot_k')},
      'tuned':met(r.get('metrics_tuned'),pm),'few':met(r.get('metrics_base_fewshot'),pm),'zero':met(r.get('metrics_base'),pm),
      'all':{k:met(r['metrics_tuned'],k) for k in r['metrics_tuned']},'min':round(r['wall_seconds']/60,1),'gb':r['train'].get('peak_gpu_gb'),'date':r['ingested_at'][:10],'code':r['code_sha'][:7],'file':r['artifact']}
    if P:
        run['s']=[round(p['tuned']['score'],3) for p in P]
        if 'base_fewshot' in P[0]: run['f']=[round(p['base_fewshot']['score'],3) for p in P]
        elif 'base' in P[0]: run['f']=[round(p['base']['score'],3) for p in P]
        if t=='imdb':
            cm=collections.Counter((p['reference']['label'],p['tuned']['output_cut'].strip().lower()) for p in P); run['cm']=[cm[a,b] for a in('positive','negative') for b in('positive','negative')]
            run['len']=[]
            for lo,hi in((0,150),(150,300),(300,10**6)):
                g=[p['tuned']['score'] for p in P if lo<=len(p['reference']['input'].split())<hi]
                run['len'].append([sum(g),len(g)])
    d['runs'].append(run); d['_P']=d.get('_P') or {}
    if P: d['_P'][r['entry_id']]=P
import random
for t,d in D['tasks'].items():
    P=d.pop('_P'); d['examples']=[]
    if t=='alpaca' or not P: continue
    rid=[r['id'] for r in d['runs'] if r['id'] in P and r['cfg']=='default'][0]; rows=P[rid]; d['ex_run']=rid
    med=sorted(p['tuned']['score'] for p in rows)[len(rows)//2]
    cut=(lambda s:s>=.5) if t!='e2e' else (lambda s:s>=med)
    g=collections.defaultdict(list)
    for i,p in enumerate(rows): g[cut(p['base_fewshot']['score']),cut(p['tuned']['score'])].append(i)
    rng=random.Random(0)
    for k,v in sorted(g.items()):
        for i in rng.sample(v,min(3,len(v))):
            p=rows[i]; ref=p['reference']; q=ref.get('input') or ref.get('mr') or ref['prompt']; ans=ref.get('label') or ref.get('gold') or ref['refs'][0]; d['examples'].append({'i':i,'k':[int(k[0]),int(k[1])],'q':q,'r':ans,'t':p['tuned']['output_cut'],'f':p['base_fewshot']['output_cut'],'ts':round(p['tuned']['score'],3),'fs':round(p['base_fewshot']['score'],3)})
    d['strata']={f'{int(a)}{int(b)}':len(v) for (a,b),v in g.items()}
D['stream']=[{k:r[k] for k in('run','seed','arm_id','step','date','acc','anchor_acc','damaged_span','served_damaged')} for r in T['stream_series'] if r['run'] in('main_run','confirm_v2')]
D['arms']=[{k:r[k] for k in('run','seed','arm_id','served_acc','served_acc_in_spans','served_acc_outside_spans','promotions','harmful_promoted','harmful_total','good_refused','good_total')} for r in T['stream_arms'] if r['run'] in('main_run','confirm_v2')]
D['hyp']=[{k:r[k] for k in('id','criterion','verdict','experiment')} for r in T['stream_hypotheses']]
D['gate']=[{k:r[k] for k in('margin','level','damage','promoted','cycles','seed')} for r in T['gate_levels']]
D['bow']=[{k:r[k] for k in('system','test_set','train_rows','accuracy','lo','hi')} for r in T['classical_baselines']]
D['curves']=collections.defaultdict(list)
ids={r['id'] for d in D['tasks'].values() for r in d['runs']}
for r in T['train_curves']:
    if r['run'] in ids: D['curves'][r['run']].append([r['step'],round(r['loss'],3)])
D['tp']=[{k:r[k] for k in('model_label','system_label','tokens_per_s','peak_gpu_gb')} for r in T['throughput'] if 'session J' in r['study_label']]
json.dump(D,open(out,'w'),separators=(',',':'))
for t,d in D['tasks'].items(): print(t,d['metric'],len(d['runs']),[ (r['cfg'],r['seed'],'s' in r) for r in d['runs']],d.get('strata')); print(d['examples'][:1])
