"""Within-scenario descriptions only. Keep raw date level results intact."""
from factor_analysis import *
from factor_predict import predictions


def totals(label,rows):
    a=sum(int(r['base_errors']) for r in rows)
    b=sum(int(r['alt_errors']) for r in rows)
    n=sum(int(r['tokens']) for r in rows)
    return dict(**label,days=len(rows),tokens=n,base_errors=a,alt_errors=b,saved=a-b,
        base_per=100*a/n,alt_per=100*b/n,gain_pp=100*(a-b)/n,
        wins=sum(int(r['saved'])>0 for r in rows),losses=sum(int(r['saved'])<0 for r in rows),
        median_gain_pp=median(float(r['gain_pp']) for r in rows))


def oracle_pairs():
    keys={'restart_given_data':('only_P','core'),'data_given_start':('only_new','core'),
          'repeat_or_mix':('repeat6','plus_mix6'),'undo_one':('legacy','undo'),
          'add_data':('legacy','P_data'),'from_history':('legacy','with_restart'),
          'extended3':('legacy','extended3'),'all_steps':('extended3','expanded'),
          'total_extra':('legacy','expanded')}
    keys.update(retrain=('only_P','P_retrain'),revert_to_zero=('only_P','plus_Z_hold'),
                start_training_only=('P_train','both_train'),B2_extra_steps=('B2only','B2plus'))
    pool=read(OUT/'oracle.csv')
    out=[]
    for tag,rs in group(pool,BASE):
        d={r['pool']:r for r in rs}
        for name,(a,b) in keys.items():
            x,y=d[a],d[b]
            saved=int(x['errors'])-int(y['errors'])
            assert saved>=0
            out.append(dict(**tag,comparison=name,base=a,alt=b,base_choice=x['winner'],alt_choice=y['winner'],
                base_errors=x['errors'],alt_errors=y['errors'],saved=saved,tokens=x['tokens'],
                gain_pp=float(x['per'])-float(y['per'])))
    write('oracle_pairs',out)
    write('oracle_increment',[totals(k,z) for k,z in group(out,GROUP+('comparison',))])


def summarize():
    oracle_pairs()
    pairs=read(OUT/'contrasts.csv')
    write('contrast_summary',[totals(k,z) for k,z in group(pairs,GROUP+('contrast','base','alt'))])
    results=[]
    for key,z in group(read(OUT/'branches.csv'),GROUP+('arm',)):
        info={k:sum(int(r[k]) for r in z) for k in ('tokens','errors','insert','delete','replace')}
        results.append(dict(**key,days=len(z),**info,per=100*info['errors']/info['tokens'],
           median_train_s=median(float(r['train_s']) for r in z),
           median_per=median(float(r['per']) for r in z),parameters=z[0]['parameters']))
    write('arm_summary',results)
    rec=[]
    for key,z in group(read(OUT/'diagnostics.csv'),GROUP+('arm','feature')):
        a=np.array([float(r['relative_shrink']) for r in z])
        b=np.array([int(r['gain_hold']) for r in z])
        threshold=1e-6
        rec.append(dict(**key,days=len(z),median_shrink_pct=100*median(a),smaller=int((a>threshold).sum()),
            larger=int((a< -threshold).sum()),fewer_errors=int((b>0).sum()),both=int(((a>threshold)&(b>0)).sum()),
            median_cos=median(float(r['cosine']) for r in z),
            shrink_gain_corr=np.corrcoef(a,b)[0,1] if len(z)>=5 and a.std()>threshold and b.std()>0 else ''))
    write('cross_effects',rec)
    predictions()
    checks=read(OUT/'restart_check.csv')
    baseline=read(OUT/'branches.csv')
    assert len(checks)*26==len(baseline)*9
    print('prefix hash mismatches',sum(int(r['same_hash'])==0 for r in checks))
    print('ineligible exposures',sum(int(r['ctc_excluded']) for r in baseline))
    print('time',sum(float(r['train_s']) for r in baseline))
    print('parameters',dict((r['arm'],r['parameters']) for r in baseline if r['arm'] in LEGACY))


if __name__=='__main__':
    summarize()
