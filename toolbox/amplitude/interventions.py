import math

from torch import nn
from torch.nn.utils import parametrize

from experiment1_calibrate import Intervention


class LogScaleBound(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.limit = math.log(factor)

    def forward(self, value):
        return value.clamp(-self.limit, self.limit)


def build(name, channels, options):
    module = Intervention(name, channels)
    if 'max_scale' in options:
        parametrize.register_parametrization(module, 'log_scale', LogScaleBound(options['max_scale']))
    return module
