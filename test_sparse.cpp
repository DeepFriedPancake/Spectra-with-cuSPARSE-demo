/*
Solve a sparse matrix using CUDA GPU code
simulating the behaviour of SparseOp::solve_ci() in PyCI
*/

#include "cnpy.h"

#include <cudasparsesymmatprod.cpp>

int main(void)
{
    // use cnpy to load binary array file
    cnpy::npz_t my_npz = cnpy::npz_load("data.npz");
    // we have the data, indptr, and indices arrays
    cnpy::NpyArray arr1 = my_npz["data"];
    cnpy::NpyArray arr2 = my_npz["indptr"];
    cnpy::NpyArray arr3 = my_npz["indices"];

    double* data = arr1.data<double>();
    long* indptr = arr2.data<long>();
    long* indices = arr3.data<long>();

    long n = 1;                         // how many eigenvalues to solve for (just 1, we want ground state)
    long N = arr2.shape[0] - 1;         // size of array, i.e. nrow and ncol
    long msize = arr1.shape[0];         // size of the sparse matrix data, i.e. number of non zero entries (nnz)
    long ncv = 30;                      // Number of Lanczos vectors to use

    // test code to see if the matrix application is working
    double* x = new double[N];
    double* y = new double[N];

    for (int i=0; i<N; i++) {
        x[i] = 1.0;
        y[i] = 0.0;
    }

    CudaSparseSymMatProd op(N, N, msize, indptr, indices, data);
    op.perform_op(x, y);
    for (int i=0; i<N; i++) {
        std::cout << y[i] << std::endl;
    }

    return 0;
}