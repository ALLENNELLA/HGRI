"""Offline attribution audit only: random-split ranges use whole days and never feed predictions."""
from factor_analysis import *
from statistics import median


def main():
    ref=defaultdict(list)
    for r in read(OUT.parent/'day_random_s42'/'pairs.csv'):
        if r['sentences']=='10':
            ref[r['scenario'],r['day'],r['feature']].append(float(r['distance']))
    obs={(r['scenario'],r['day'],r['feature'],int(r['other_start'])+9):r
        for r in read(STABLE/'lag_pairs.csv') if r['lag']=='10'}
    d={(r['scenario'],r['day'],r['feature']):r for r in read(OUT.parent/'day_random_s42'/'daily.csv') if r['sentences']=='10'}
    out=[]
    for state in read(OUT/'decision.csv'):
        t=int(state['after'])
        for f in KEYS:
            k=(state['scenario'],state['day'],f)
            assert len(ref[k])==50
            observed=obs[k+(t,)]
            key={s:state[s] for s in BASE}
            q=np.quantile(ref[k],.95)
            change=float(observed['distance'])
            model=float(state['change_'+f])
            out.append(dict(**key,feature=f,same_day_cos=d[k]['within_cos'],other_day_cos=d[k]['between_cos'],
                 cos_gap=d[k]['cos_gap'],cross_block=observed['cross'],random_median=median(ref[k]),random_p95=q,
                 frozen_adjacent=change,frozen_exceeds=int(change>q),
                 same_data_model_distance=model,model_exceeds=int(model>q)))
    write('noise_audit',out)
    summary=[]
    for key,rs in group(out,GROUP+('feature',)):
        summary.append(dict(**key,days=len(rs),median_cos_gap=median(float(r['cos_gap']) for r in rs),
                           adjacent_above=sum(r['frozen_exceeds'] for r in rs),
                           model_above=sum(r['model_exceeds'] for r in rs),
                           block_crossings=sum(int(r['cross_block']) for r in rs)))
    write('noise_summary',summary)


if __name__=='__main__':main()
