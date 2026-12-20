from . import DecoderAdapter


class FoggAdapter(DecoderAdapter):
    name = 'Fogg MU5'

    def positions(self):
        model = self.decoder.decoder
        return self.positions_for(model.patch, model.blocks, model.head)

    def forward_with_lengths(self, inputs, lengths):
        return self.decoder.forward_with_lengths(self.input_boundary(inputs), lengths)
