import argparse
import json
import os
import random
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import scipy.io
import torch
from rapidfuzz.distance import Levenshtein
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from cross_subject.data import PhonemeTokenizer, _clean_sentence
from src.model_a.models.Conformer import ConformerDecoder


PROJECT = Path(os.environ.get('HGRI_PROJECT_ROOT', '.')).resolve()
SOURCE = PROJECT / 'cross_subject'
RUN = Path(__file__).resolve().parent / 'experiment1'
HISTORY = {'t12': 15, 't15': 30}
KERNEL, STRIDE = 32, 4


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def partitions(subject):
    days = defaultdict(lambda: defaultdict(list))
    with (SOURCE / 'manifests/trials.jsonl').open() as handle:
        for line in handle:
            record = json.loads(line)
            if record['subject'] != subject or record['split'] == 'holdout':
                continue
            path = Path(record['path'])
            day = path.stem if subject == 't12' else path.parent.name
            days[day][record['split']].append(record)
    dates = sorted(days)
    past = dates[:HISTORY[subject]]
    future = dates[HISTORY[subject]:]
    assert len(past) == HISTORY[subject] and all(days[day]['train'] for day in past)
    assert all(not (set(trial_id(rec) for rec in splits['val']) &
                    set(trial_id(rec) for rec in splits['test'])) for splits in days.values())
    return days, past, future


def trial_id(record):
    path = Path(record['path'])
    return f"{path.parent.name}/{path.name}:{record.get('index', record.get('key'))}"


@lru_cache(maxsize=2)
def load_mat(path):
    return scipy.io.loadmat(path, variable_names=['tx1', 'spikePow', 'sentenceText'])


def load_trials(records):
    tokenizer = PhonemeTokenizer(SOURCE / 'configs/phoneme_vocab.json')
    encode = lru_cache(maxsize=None)(tokenizer.encode)
    examples = []
    file_groups = defaultdict(list)
    for record in records:
        file_groups[record['path']].append(record)
    for path, group_records in file_groups.items():
        if group_records[0]['backend'] == 'mat':
            data = load_mat(path)
            for record in group_records:
                index = record['index']
                features = np.concatenate([data[name][0, index] for name in ('tx1', 'spikePow')], axis=-1)
                phone_ids = encode(_clean_sentence(data['sentenceText'][index]))
                examples.append((torch.from_numpy(features.astype(np.float32)), torch.from_numpy(phone_ids), trial_id(record)))
        else:
            with h5py.File(path, 'r') as handle:
                for record in group_records:
                    trial = handle[record['key']]
                    features = np.asarray(trial['input_features'], dtype=np.float32)
                    phone_ids = encode(_clean_sentence(trial.attrs['sentence_label']))
                    examples.append((torch.from_numpy(features), torch.from_numpy(phone_ids), trial_id(record)))
    return examples


def training_stats(examples):
    channel_sum = torch.zeros(examples[0][0].shape[-1], dtype=torch.float64)
    squared_sum = torch.zeros_like(channel_sum)
    frames = 0
    for signal, _, _ in examples:
        channel_sum += signal.sum(dim=0, dtype=torch.float64)
        squared_sum += signal.square().sum(dim=0, dtype=torch.float64)
        frames += len(signal)
    mean = channel_sum / frames
    std = (squared_sum / frames - mean.square()).clamp_min(1e-8).sqrt()
    return mean.float(), std.float()


def normalize(examples, mean, std):
    for signal, _, _ in examples:
        signal.sub_(mean).div_(std)
        if not torch.isfinite(signal).all():
            raise ValueError('Non-finite normalized signal')


def decode_model(channels, device):
    return ConformerDecoder(
        neural_dim=channels, n_classes=40, hidden_dim=256, layer_dim=3, num_heads=8,
        dropout=0.4, device=str(device), strideLen=STRIDE, kernelLen=KERNEL,
        gaussianSmoothWidth=2.0, use_group_norm=False, use_local_attention=True,
    ).to(device)


def batches(examples, batch_size, shuffle):
    order = sorted(range(len(examples)), key=lambda index: len(examples[index][0]))
    groups = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(groups)
    for indices in groups:
        signals, labels, ids = zip(*(examples[index] for index in indices))
        lengths = torch.tensor([len(signal) for signal in signals])
        label_lengths = torch.tensor([len(label) for label in labels])
        inputs = pad_sequence(signals, batch_first=True)
        if inputs.shape[1] < KERNEL:
            inputs = torch.nn.functional.pad(inputs, (0, 0, 0, KERNEL - inputs.shape[1]))
        yield inputs, lengths, labels, label_lengths, ids


def run_epoch(model, examples, device, batch_size, optimizer=None, intervention=None, save_output=False):
    training = optimizer is not None
    updated_parameters = [parameter for group in optimizer.param_groups for parameter in group['params']] if training else []
    total_loss = 0.0
    optimizer_steps = 0
    trials, scored, impossible, target_tokens = 0, 0, 0, 0
    errors = dict.fromkeys(('insert', 'delete', 'replace'), 0)
    outputs = []
    ctc_loss = nn.CTCLoss(blank=0, reduction='sum')
    with torch.set_grad_enabled(training):
        for inputs, lengths, labels, label_lengths, ids in batches(examples, batch_size, training):
            inputs = inputs.to(device)
            if intervention is not None:
                inputs, lengths = intervention(inputs, lengths)
            if hasattr(model, 'forward_with_lengths'):
                logits, output_lengths = model.forward_with_lengths(inputs, lengths)
            else:
                output_lengths = ((lengths - KERNEL) // STRIDE + 1).clamp_min(0)
                logits = model(inputs)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite decoder emissions')
            minimum = label_lengths + torch.tensor([int((label[1:] == label[:-1]).sum()) for label in labels])
            eligible = output_lengths >= minimum
            impossible += int((~eligible).sum())
            if eligible.any():
                mask = eligible.to(device)
                targets = torch.cat([label for label, valid in zip(labels, eligible.tolist()) if valid]).to(device)
                logits_valid = logits[mask].float().log_softmax(-1).transpose(0, 1)
                loss = ctc_loss(logits_valid, targets, output_lengths[eligible], label_lengths[eligible])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite CTC loss')
                scored += int(eligible.sum())
                total_loss += float(loss.detach())
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    (loss / eligible.sum().item()).backward()
                    torch.nn.utils.clip_grad_norm_(updated_parameters, 5.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer_steps += 1
            trials += len(labels)
            if not training:
                predictions = logits.detach().argmax(-1).cpu()
                for prediction, label, length, trial in zip(predictions, labels, output_lengths.tolist(), ids):
                    frames = prediction[:length].tolist()
                    hypothesis = [token for index, token in enumerate(frames) if token and (index == 0 or token != frames[index - 1])]
                    reference = label.tolist()
                    for operation in Levenshtein.editops(reference, hypothesis):
                        errors[operation.tag] += 1
                    target_tokens += len(reference)
                    if save_output:
                        outputs.append({'trial': trial, 'reference': reference, 'hypothesis': hypothesis, 'emission_argmax': frames})
    metrics = {'ctc': total_loss / scored if scored else None, 'trials': trials, 'ctc_infeasible': impossible}
    if training:
        metrics['optimizer_steps'] = optimizer_steps
    else:
        metrics.update({'per': 100 * sum(errors.values()) / target_tokens, 'reference_tokens': target_tokens,
                        'insertion': errors['insert'], 'deletion': errors['delete'], 'substitution': errors['replace']})
    return metrics, outputs


def train_base(subject, seed, epochs, batch_size, max_steps):
    setup(seed)
    device = torch.device('cuda')
    output = RUN / 'base' / subject / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'finished.json').exists():
        print(f'Already complete: {output}', flush=True)
        return
    days, past, future = partitions(subject)
    excluded = [day for day in future if not all(days[day][split] for split in ('train', 'val', 'test'))]
    write_json(output / 'protocol.json', {'subject': subject, 'seed': seed, 'history': past,
               'target_counts': {day: {split: len(records) for split, records in days[day].items()} for day in future},
               'excluded_targets': excluded, 'epochs': epochs, 'batch_size': batch_size, 'max_steps': max_steps,
               'lr': 0.0005, 'patience': 12, 'normalization': 'fixed history train channel statistics',
               'manifest': str(SOURCE / 'manifests/trials.jsonl')})
    started = time.monotonic()
    train = load_trials([record for day in past for record in days[day]['train']])
    val = load_trials([record for day in past for record in days[day]['val']])
    center, scale = training_stats(train)
    normalize(train, center, scale)
    normalize(val, center, scale)
    model = decode_model(len(center), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    print(f'{subject} seed={seed} history={len(past)} train={len(train)} val={len(val)} channels={len(center)} excluded={excluded}', flush=True)
    best = float('inf')
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        tick = time.monotonic()
        model.train()
        training, _ = run_epoch(model, train, device, batch_size, optimizer)
        model.eval()
        validation, _ = run_epoch(model, val, device, 1)
        if validation['per'] < best:
            best_epoch, best = epoch, validation['per']
            checkpoint = {'model': model.state_dict(), 'center': center, 'scale': scale, 'epoch': epoch, 'val': validation}
            torch.save(checkpoint, output / 'best.tmp')
            os.replace(output / 'best.tmp', output / 'best.pt')
        print(json.dumps({'epoch': epoch, 'train': training, 'val': validation, 'seconds': round(time.monotonic() - tick, 1)}), flush=True)
        if epoch - best_epoch >= 12 or epoch * ((len(train) + batch_size - 1) // batch_size) >= max_steps:
            break
    write_json(output / 'finished.json', {'best_epoch': best_epoch, 'best_val_per': best, 'seconds': time.monotonic() - started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('subject', choices=HISTORY)
    parser.add_argument('seed', type=int, choices=(42, 43, 44))
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-steps', type=int, default=20000)
    args = parser.parse_args()
    train_base(args.subject, args.seed, args.epochs, args.batch_size, args.max_steps)
