import math

import torch
from torch import nn
from torch.nn import functional as F


def frame_network(channels, output):
    return nn.Sequential(nn.Linear(channels, channels), nn.Dropout(0.2), nn.ReLU(),
                         nn.Linear(channels, channels), nn.Dropout(0.2), nn.ReLU(),
                         nn.Linear(channels, output))


class FrameGenerator(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.residual = frame_network(channels, channels)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, frames):
        return frames + self.residual(frames)


def cycle_outputs(to_history, to_target, history, target):
    mapped_history, mapped_target = to_history(target), to_target(history)
    cycle = F.l1_loss(to_target(mapped_history), target) + F.l1_loss(to_history(mapped_target), history)
    identity = F.l1_loss(to_history(history), history) + F.l1_loss(to_target(target), target)
    return mapped_history, mapped_target, cycle, identity


def adversarial(discriminator, frames, real):
    return (discriminator(frames) - float(real)).square().mean()


def fit_cycle(model, target_train, history, evaluate, device, seed, smoke):
    to_history = model.to_history.requires_grad_(True)
    channels = history.shape[-1]
    to_target = FrameGenerator(channels).to(device)
    history_discriminator = frame_network(channels, 1).to(device)
    target_discriminator = frame_network(channels, 1).to(device)
    modules = (to_history, to_target, history_discriminator, target_discriminator)
    generators = torch.optim.Adam([*to_history.parameters(), *to_target.parameters()], lr=1e-3)
    critics = torch.optim.Adam([*history_discriminator.parameters(), *target_discriminator.parameters()], lr=1e-2)
    history = history.to(device)
    target = torch.cat([signal for signal, _, _ in target_train]).to(device)
    sampler = torch.Generator(device=device).manual_seed(seed)
    batch_size = 256
    best = (float('inf'), float('inf'))
    trajectory = []
    for epoch in range(2 if smoke else 41):
        totals = torch.zeros(4, device=device)
        steps = 0
        if epoch:
            to_history.train()
            order = torch.randperm(len(target), device=device, generator=sampler)
            for indices in order.split(batch_size):
                target_batch = target[indices]
                history_rows = torch.randint(len(history), (len(indices),), device=device, generator=sampler)
                history_batch = history[history_rows]
                for critic in modules[2:]:
                    critic.requires_grad_(False)
                generators.zero_grad(set_to_none=True)
                mapped_history, mapped_target, cycle, identity = cycle_outputs(to_history, to_target, history_batch, target_batch)
                gan = adversarial(history_discriminator, mapped_history, True) + adversarial(target_discriminator, mapped_target, True)
                (gan + 5 * (cycle + identity)).backward()
                generators.step()
                for critic in modules[2:]:
                    critic.requires_grad_(True)
                critics.zero_grad(set_to_none=True)
                disc = 0.5 * (adversarial(history_discriminator, history_batch, True)
                              + adversarial(history_discriminator, mapped_history.detach(), False)
                              + adversarial(target_discriminator, target_batch, True)
                              + adversarial(target_discriminator, mapped_target.detach(), False))
                disc.backward()
                critics.step()
                totals += torch.stack((gan, cycle, identity, disc)).detach()
                steps += 1
                if smoke and steps == 3:
                    break
        model.eval()
        validation = evaluate()
        values = (totals / max(steps, 1)).tolist()
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Non-finite CycleGAN training losses')
        trajectory.append(dict(epoch=epoch, val=validation, optimizer_steps=steps * 2,
                               generator_steps=steps, gan=values[0], cycle=values[1], identity=values[2],
                               discriminator=values[3]))
        score = (validation['per'], validation['ctc'])
        if score < best:
            best, selected = score, epoch
            weights = {name: value.detach().cpu().clone() for name, value in to_history.state_dict().items()}
        if epoch - selected >= 8:
            break
    to_history.load_state_dict(weights)
    return selected, trajectory, dict(training_parameters=sum(p.numel() for module in modules for p in module.parameters()),
                                      inference_parameters=sum(p.numel() for p in to_history.parameters()),
                                      history_frames=len(history), target_frames=len(target), batch_size=batch_size,
                                      generator_lr=1e-3, discriminator_lr=1e-2, cycle_weight=5, identity_weight=5,
                                      target_train_labels_used=False, target_validation_labels_used=True)
