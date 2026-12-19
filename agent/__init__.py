"""A policy receives only the observations and a public tool catalog."""


def rule_policy(observations, catalog):
    choices = {'amplitude_shift': 'A4', 'baseline_shift': 'A5',
               'subspace_shift': 'S3', 'temporal_shift': 'T2'}
    scores = observations['metrics']
    ranked = sorted(choices, key=lambda name: scores[name]['percentile'], reverse=True)
    if scores['amplitude_shift']['percentile'] >= 0.75 and scores['baseline_shift']['percentile'] >= 0.75:
        choices['amplitude_shift'] = 'A5'
    tools = []
    for metric in ranked:
        tool = choices[metric]
        if scores[metric]['percentile'] >= 0.75 and tool in catalog['tools'] and tool not in tools:
            tools.append(tool)
    if not tools:
        return None
    plan = {'tool': tools[0], 'position': 'input', 'strategy': 'freeze_backbone',
            'learning_rate': 0.003, 'max_epochs': 16}
    if len(tools) > 1:
        plan['fallback'] = tools[1]
    return plan
