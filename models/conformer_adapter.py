from . import DecoderAdapter


class ConformerAdapter(DecoderAdapter):
    name = 'Conformer'

    def positions(self):
        model = self.decoder
        return self.positions_for(model.input_projection, model.conformer_blocks, model.fc_decoder_out)

    def forward_with_lengths(self, inputs, lengths):
        model = self.decoder
        sizes = ((lengths - model.kernelLen) // model.strideLen + 1).clamp_min(0)
        return model(self.input_boundary(inputs)), sizes
