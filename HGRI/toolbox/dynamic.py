"""Window-level diagnostic registry. All fields must be available before action selection."""
from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class Detector:
    name: str
    labels: str
    inputs: tuple
    compute: object

    def __call__(self, observed):
        missing = [key for key in self.inputs if key not in observed or observed[key] is None]
        if missing:
            return {'available':False, 'missing':missing}
        value = self.compute(*(observed[k] for k in self.inputs))
        return {'available':value is not None,'value':value}


def pearson_distance(a,b):
    if len(a)!=len(b) or len(a)<2:
        return None
    x=[v-sum(a)/len(a) for v in a]
    y=[v-sum(b)/len(b) for v in b]
    denom=sqrt(sum(v*v for v in x)*sum(v*v for v in y))
    return 1-sum(i*j for i,j in zip(x,y))/denom if denom else None


def tuning(past,now):
    # Inputs are externally aligned, phoneme-keyed mean responses in matching channel order.
    common=sorted(set(past)&set(now))
    if len(common)<2 or any(len(past[k])!=len(now[k]) for k in common):
        return None
    return pearson_distance(*[[v for k in common for v in x[k]] for x in (past,now)])


def layer_distance(past,now):
    if not past or past.keys()!=now.keys():
        return None
    result={}
    for k in past:
        if not len(past[k]) or len(past[k])!=len(now[k]):
            return None
        result[k]=sqrt(sum((a-b)**2 for a,b in zip(past[k],now[k]))/len(now[k]))
    return result


def fields(name,labels,*keys):
    return Detector(name,labels,keys,lambda *args:dict(zip(keys,args)))


CATALOG={
    'D01':fields('通道基线距离','none','current_baseline_shift'),
    'D02':fields('通道对数标准差距离','none','current_amplitude_shift'),
    'D03':fields('近恒定与极端方差通道比例','none','current_near_flat','current_extreme_sd'),
    'D04':fields('前 8 维子空间投影距离','none','current_subspace_shift'),
    'D05':Detector('已对齐音素响应矩阵相关距离','aligned',('history_tuning','current_tuning'),tuning),
    'D06':fields('自相关距离','none','current_temporal_shift'),
    'D07':fields('Blank 均值与每帧输出量','none','current_blank','current_output_per_frame'),
    'D07L':Detector('预测与参考长度比','transcript',('current_output','current_tokens'),
                    lambda h,t:h/t if t else None),
    'D08':Detector('已匹配音素中的替换占比','transcript',('current_replace','current_tokens','current_delete'),
                   lambda r,t,d:r/(t-d) if t>d else None),
    'D09':Detector('各层均值向量的均方根距离','none',('history_layers','current_layers'),layer_distance),
    'D10':fields('上一动作相对同状态保持分支多错的个数','transcript+shadow','D10_last_excess_errors'),
}


def inspect(observed,labels=False):
    return {code:tool(observed) for code,tool in CATALOG.items() if labels or tool.labels=='none'}
