from torch import nn


class DecoderAdapter(nn.Module):
    """The input boundary is after historical normalization, before the decoder."""

    def __init__(self, decoder, channels):
        super().__init__()
        self.decoder = decoder
        self.channels = channels
        self.input_boundary = nn.Identity()

    def positions(self):
        raise NotImplementedError

    def capabilities(self):
        operations = {key: ['observe'] for key in self.positions()}
        operations['input'].append('transform')
        operations['output'].append('train_head')
        return {'model': self.name, 'channels': self.channels, 'positions': operations,
                'strategies': ['freeze_backbone', 'joint_training']}

    def resolve(self, position):
        if position not in self.positions():
            raise ValueError(f'Unsupported position {position} on {self.name}')
        return self.positions()[position]

    def forward(self, inputs, lengths):
        return self.forward_with_lengths(inputs, lengths)

    def positions_for(self, projection, blocks, head):
        return {'input': self.input_boundary, 'projection': projection, 'encoder.early': blocks[0],
                'encoder.middle': blocks[len(blocks) // 2], 'encoder.late': blocks[-1],
                'output': head, 'logits': head}


def adapt(architecture, decoder, channels):
    from .conformer_adapter import ConformerAdapter
    from .fogg_adapter import FoggAdapter

    adapters = {cls.name: cls for cls in (ConformerAdapter, FoggAdapter)}
    if architecture not in adapters:
        raise ValueError(f'Unregistered decoder: {architecture}')
    adapter = adapters[architecture](decoder, channels)
    adapter.positions()
    return adapter
