from pathlib import Path
import csv, itertools, json, sys, traceback
root = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
from eval import evaluation_args
from run_common import environment, Trace
models = sorted(Path('runs').glob('actor-fit-*/model.zip'), reverse=True)
models += sorted(Path('runs').glob('curriculum-A-*/model.zip'), reverse=True)
models += sorted(p for p in Path('runs').glob('curriculum-A-*/*/model.zip') if p.parent.name!='mixed')
models += sorted(Path('runs').glob('reward-pilot-*/model.zip'))
models += sorted(Path('runs').glob('ppo-check-*/model.zip'))
def load(path):
    return evaluation_args(['--model', str(path), '--original_braking', '--scenario', 'clear', '--seed', '205'])
args,model=load(models[0])
args.output_dir=root/'session'
summary=[]
with environment(args) as env:
    for idx,p in enumerate(models):
        if idx:
            cfg,model=load(p)
            args.roadside=cfg.roadside
        assert model.observation_space==env.observation_space
        out=root/p.parent.relative_to('runs')
        out.mkdir(exist_ok=False,parents=True)
        state,_=env.reset(seed=args.seed)
        records=[]
        with (out/'steps.csv').open('w',newline='') as file:
            trace=Trace(file)
            for tick in range(args.max_steps):
                action,_=model.predict(state,deterministic=True)
                state,_,done,truncated,info=env.step(action)
                assert info['control_reason']=='request' and not info['override']
                assert info['requested_kmh'] or info['brake']==1.0
                trace.write(info)
                records.append(info)
                if done or truncated: break
        stops=[]
        for (light,state),group in itertools.groupby(records,lambda r:(r['light_id'],r['light_state'])):
            if not light or state!=0:continue
            series=list(group)
            held=[r for r in series if r['speed_mps']<.2]
            if held:
                stops.append([light,round(held[0]['light_m'],2),round(held[-1]['light_m'],2),len(held)])
        row=dict(model=str(p),seed=205,route=args.route,original_braking=True,steps=env.steps,outcome=info['outcome'],violations=env.events.red_violations,stops=stops)
        print('RESULT',row,flush=True)
        summary.append(row)
        (out/'result.json').write_text(json.dumps(row,indent=2))
        (root/'summary.json').write_text(json.dumps(summary,indent=2))
