#include "cudasparsesymmatprod.h"

#define EIGEN_DEFAULT_DENSE_INDEX_TYPE long
#include <Eigen/Core>
#include <Eigen/SparseCore>

CudaSparseSymMatProd::CudaSparseSymMatProd(long nrow, long ncol, long nnz, 
                                           const long* h_indptr, const long* h_indices, const double* h_data) 
    : nrow_(nrow), ncol_(ncol) {
    // use Eigen to symmetrize the source data into a full symmetric matrix
    // automatically mirrors the lower triangle to the upper triangle
    typedef Eigen::Map<const Eigen::SparseMatrix<double, Eigen::RowMajor, long>> MappedSparseMatrix;
    MappedSparseMatrix lower_mat(nrow, ncol, nnz, h_indptr, h_indices, h_data, 0);
    Eigen::SparseMatrix<double, Eigen::RowMajor, long> full_mat = lower_mat.selfadjointView<Eigen::Lower>();
    
    // Extract the newly expanded CSR arrays and size
    long nnz_ = full_mat.nonZeros();
    const long* full_indptr = full_mat.outerIndexPtr();
    const long* full_indices = full_mat.innerIndexPtr();
    const double* full_data = full_mat.valuePtr();

    // 1. Allocate memory on the GPU (d_ stands for device)
    cudaMalloc((void**)&d_indptr_, (nrow_ + 1) * sizeof(long));
    cudaMalloc((void**)&d_indices_, nnz_ * sizeof(long));
    cudaMalloc((void**)&d_data_, nnz_ * sizeof(double));
    
    // 2. Copy the matrix from CPU (Host) to GPU (Device)
    cudaMemcpy(d_indptr_, full_indptr, (nrow_ + 1) * sizeof(long), cudaMemcpyHostToDevice);
    cudaMemcpy(d_indices_, full_indices, nnz_ * sizeof(long), cudaMemcpyHostToDevice);
    cudaMemcpy(d_data_, full_data, nnz_ * sizeof(double), cudaMemcpyHostToDevice);
    
    // 3. Initialize cuSPARSE
    cusparseCreate(&handle_);
    
    // 4. Create the Sparse Matrix Descriptor
    // This tells cuSPARSE how to read our raw memory as a CSR matrix
    cusparseCreateCsr(&mat_descr_, nrow_, ncol_, nnz_,
                      d_indptr_, d_indices_, d_data_,
                      CUSPARSE_INDEX_64I, // Our indices are 'long' (64-bit int)
                      CUSPARSE_INDEX_64I,
                      CUSPARSE_INDEX_BASE_ZERO, 
                      CUDA_R_64F);        // Our data is 'double' (64-bit float)
}

void CudaSparseSymMatProd::perform_op(const double* h_x, double* h_y) const {
    double alpha = 1.0;
    double beta = 0.0; // We are calculating y = alpha * A * x + beta * y

    // 1. Allocate and copy the input vector 'x' to the GPU
    double *d_x, *d_y;
    cudaMalloc((void**)&d_x, ncol_ * sizeof(double));
    cudaMalloc((void**)&d_y, nrow_ * sizeof(double));
    cudaMemcpy(d_x, h_x, ncol_ * sizeof(double), cudaMemcpyHostToDevice);

    // 2. Create Dense Vector Descriptors for x and y
    cusparseDnVecDescr_t vecX, vecY;
    cusparseCreateDnVec(&vecX, ncol_, d_x, CUDA_R_64F);
    cusparseCreateDnVec(&vecY, nrow_, d_y, CUDA_R_64F);

    // 3. cuSPARSE needs a temporary "scratchpad" buffer for its calculations
    size_t bufferSize = 0;
    void* dBuffer = nullptr;
    
    // Ask cuSPARSE how much buffer space it needs for this specific matrix
    cusparseSpMV_bufferSize(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha, mat_descr_, vecX, &beta, vecY, CUDA_R_64F,
                            CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize);
    cudaMalloc(&dBuffer, bufferSize);

    // 4. THE EXECUTION: Run the highly optimized Matrix-Vector multiplication
    cusparseSpMV(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE,
                 &alpha, mat_descr_, vecX, &beta, vecY, CUDA_R_64F,
                 CUSPARSE_SPMV_ALG_DEFAULT, dBuffer);

    // 5. Copy the result back to the CPU for Spectra to use
    cudaMemcpy(h_y, d_y, nrow_ * sizeof(double), cudaMemcpyDeviceToHost);

    // 6. Clean up (Again, in a real scenario, cache these rather than freeing!)
    cudaFree(dBuffer);
    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
    cudaFree(d_x);
    cudaFree(d_y);
}

CudaSparseSymMatProd::~CudaSparseSymMatProd() {
    cusparseDestroySpMat(mat_descr_);
    cusparseDestroy(handle_);
    cudaFree(d_indptr_);
    cudaFree(d_indices_);
    cudaFree(d_data_);
}