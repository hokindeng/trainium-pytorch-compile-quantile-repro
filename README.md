# torch.compile: torch.quantile returns a neighbouring element instead of interpolating

**Area:** torch.compile · wrong result, no error · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** a few minutes

Under `torch.compile(backend="neuron")`, `torch.quantile(x, q, dim=1)` returns an element of the sorted row instead of the linear interpolation between two neighbours. `q=0` and `q=1` are right; `0.25`, `0.3`, `0.5` and `0.75` are wrong. For row 0 below the compiled values are index 4 of the sorted row for both `q=0.25` and `q=0.3`, index 8 for `q=0.5` and index 11 for `q=0.75`. Same for `torch.nanquantile` and for a flattened input. Eager mode on the device is correct. Nothing is raised.

## Expected

The compiled result equals the eager and CPU result.

## Why it matters

Quantiles are used for robust losses, clipping thresholds and masking ratios. The compiled value is an element of the input, so it looks plausible and the error is easy to miss.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (quantile on CPU, eager and compiled).

## Output on trn2

```
$ python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
q=0.0
  cpu       [-2.1152, -1.6959, -1.5867, -1.5312]
  eager     [-2.1152, -1.6959, -1.5867, -1.5312] ok
  compiled  [-2.1152, -1.6959, -1.5867, -1.5312] ok
q=0.25
  cpu       [-0.6069, -0.65, -0.3404, -0.4725]
  eager     [-0.6069, -0.65, -0.3404, -0.4725] ok
  compiled  [-0.4339, -0.5855, -0.2897, -0.4462] WRONG
q=0.3
  cpu       [-0.3749, -0.4634, -0.196, -0.4207]
  eager     [-0.3749, -0.4634, -0.196, -0.4207] ok
  compiled  [-0.4339, -0.5855, -0.2897, -0.4462] WRONG
q=0.5
  cpu       [-0.0637, 0.3751, 0.0825, -0.0262]
  eager     [-0.0637, 0.3751, 0.0825, -0.0262] ok
  compiled  [0.1198, 0.5667, 0.1124, 0.1778] WRONG
q=0.75
  cpu       [0.4355, 0.8317, 0.4616, 0.9185]
  eager     [0.4355, 0.8317, 0.4616, 0.9185] ok
  compiled  [0.35, 0.7935, 0.4412, 0.8728] WRONG
q=1.0
  cpu       [1.2377, 1.853, 2.3022, 3.4105]
  eager     [1.2377, 1.853, 2.3022, 3.4105] ok
  compiled  [1.2377, 1.853, 2.3022, 3.4105] ok
sorted row 0: [-2.1152, -1.2633, -1.1524, -1.1258, -0.4339, -0.316, -0.2506, -0.2473, 0.1198, 0.3081, 0.3223, 0.35, 0.692, 0.8487, 1.1168, 1.2377]
RESULT: BUG REPRODUCED (4 of 6 quantiles wrong when compiled)
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1071](https://github.com/aws-neuron/torch-neuronx/issues/1071).

Author: Hokin Deng · License: Apache-2.0
