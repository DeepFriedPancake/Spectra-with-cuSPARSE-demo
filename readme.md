# Spectra with cuSPARSE demo

A proof of concept using modified code excerpt from PyCI modified to become 2 short programs with CPU and GPU versions.
Demonstrates that the eigensolver in PyCI can have CUDA cuSPARSE to be used for matrix operation integrated to the Spectra solver to achieve higher performance.

## Requirements

1. data file \
`data.npz` is a sparse matrix CSR array file generated from intermediate objects from PyCI test cases code, used as an ah hoc test input.
```python
filename = "h2o_ccpvdz"
wfn_type = pyci.doci_wfn
occs = (5, 5)

ham = pyci.secondquant_op(datafile("{0:s}.fcidump".format(filename)))
wfn = wfn_type(ham.nbasis, *occs)
wfn.add_all_dets()
op = pyci.sparse_op(ham, wfn)

np.savez('data.npz', data=op.data(), indptr=op.indptr(), indices=op.indices())
```

2. Eigen and Spectra \
Include them in your `/usr/local/include/` before compiling

3. cnpy \
A C++ library for reading python numpy array files. Can be downloaded [here](https://github.com/rogersce/cnpy.git) \
Installation guides: [from original author](https://github.com/rogersce/cnpy#installation) [adapted by Kevin](https://qchem-wikijs.deepfriedpancake.com/en/references/cnpy) \
Install and build this library in sibling directories of the directory containing this repo

## Compiling

Given that you have Nvidia CUDA development toolkit installed, do the following:

CPU version:
```bash
g++ solve_sparse_cpu.cpp -L/usr/local/lib -lcnpy -lz -o solve_sparse_cpu.out
```

GPU version:
```bash
nvcc solve_sparse_gpu.cpp -I./includes -L/usr/local/lib -lcnpy -lz -lcusparse -o solve_sparse_gpu.out
```

## Example output

On Kevin's machine (AMD Ryzen 3600, Nvidia RTX 3060 12GB):
```
$ g++ solve_sparse_cpu.cpp -L/usr/local/lib -lcnpy -lz -o solve_sparse_cpu.out
$ nvcc solve_sparse_gpu.cpp -I./includes -L/usr/local/lib -lcnpy -lz -lcusparse -o solve_sparse_gpu.out
$ ./solve_sparse_cpu.out
ground energy: -77.9701
time taken: 30.5014[s]
$ ./solve_sparse_gpu.out
ground energy: -77.9701
time taken: 5.96182[s]
```

This sees a speed up of more than 5 times in `h2o_ccpvdz` from PyCI test data (size 42504 square matrix with 2061444 non zero elements). \
However, the version compiled with CMake and ran using python code using the function bindings is still faster, at 0.977 seconds. \
The ground energy here does not immediately match the result from the full installation of PyCI which gives `-75.6346` but will be correct adding back the `ecore` (nuclei energy) term