"""Exit code 0 if this PyTorch build can compute on the GPU, 1 if the CPU has to be used."""
import sys

import torch


def main():
    if not torch.cuda.is_available():
        print('[demo] no GPU visible, using the CPU')
        return 1
    print('[demo] PyTorch', torch.__version__, 'for', ' '.join(torch.cuda.get_arch_list()),
          '| GPU', torch.cuda.get_device_name(0))
    try:
        x = torch.rand(1, 3, 64, 64, device='cuda', requires_grad=True)
        y = torch.nn.functional.conv2d(x, torch.rand(8, 3, 3, 3, device='cuda')).flatten(2)
        torch.bmm(y, y.transpose(1, 2)).sum().backward()
        if torch.isfinite(x.grad).all():
            return 0
        print('[demo] the GPU gives invalid numbers')
    except RuntimeError as e:
        print('[demo] the GPU test failed:', str(e).splitlines()[0])
    print('[demo] this PyTorch build cannot use the GPU, using the CPU')
    return 1


if __name__ == '__main__':
    sys.exit(main())
