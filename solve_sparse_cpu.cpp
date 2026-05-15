/*
Solve a sparse matrix using CPU code
simulating the behaviour of SparseOp::solve_ci() in PyCI
*/
#include <chrono>

#include "cnpy.h"

#define EIGEN_DEFAULT_DENSE_INDEX_TYPE long
#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <Spectra/MatOp/SparseSymMatProd.h>
#include <Spectra/SymEigsSolver.h>

double example_solve_ci(const long n, const long N, const long msize, const long ncv, const long maxiter, const double tol, long* indptr, long* indices, double* data) {
    const long ncol = N;
    const long nrow = N;

    typedef Eigen::Map<const Eigen::SparseMatrix<double, Eigen::RowMajor, long>> SparseMatrix;
    // SparseMatrix mat(nrow, ncol, size, &indptr[0], &indices[0], &data[0], 0);
    SparseMatrix mat(nrow, ncol, msize, indptr, indices, data, 0);
    Spectra::SparseSymMatProd<double, Eigen::Lower, Eigen::RowMajor, long> op(mat);
    Spectra::SymEigsSolver<Spectra::SparseSymMatProd<double, Eigen::Lower, Eigen::RowMajor, long>>
        eigs(op, n, (ncv != -1) ? ncv : std::min(nrow, std::max(n * 2 + 1, 20L)));

    eigs.init();

    eigs.compute(Spectra::SortRule::SmallestAlge, (maxiter != -1) ? maxiter : n * nrow * 10, tol);
    if (eigs.info() != Spectra::CompInfo::Successful)
        throw std::runtime_error("did not converge");

    return eigs.eigenvalues()[0];
}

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

    // this is the resulting solved eigenvalue
    std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
    double en = example_solve_ci(n, N, msize, ncv, -1, 1.0e-6, indptr, indices, data);
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();

    std::cout << "ground energy: " << en << std::endl;
    std::cout << "time taken: " << ((double) std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count()) / 1000000.0 << "[s]" << std::endl;
    
    return 0;
}