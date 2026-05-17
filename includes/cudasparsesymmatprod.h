#include <cuda_runtime.h>
#include <cusparse.h>
#include <stdexcept>

class CudaSparseSymMatProd {
public:
    using Scalar = double;  // A typedef named "Scalar" is required
    
    long nrow_, ncol_, nnz_;
    
    // GPU Memory Pointers
    long *d_indptr_, *d_indices_;
    double *d_data_;
    double *d_x, *d_y;
    
    // cuSPARSE state
    cusparseHandle_t handle_;
    cusparseSpMatDescr_t mat_descr_;

    // cuSPARSE fields
    cusparseDnVecDescr_t vecX, vecY;
    size_t bufferSize;
    void* dBuffer;

public:
    // Constructor (Setup)
    CudaSparseSymMatProd(long nrow, long ncol, long nnz, 
                         const long* h_indptr, const long* h_indices, const double* h_data);
    
    // Destructor (Cleanup)
    ~CudaSparseSymMatProd();
    
    // Spectra required methods
    long rows() const { return nrow_; }
    long cols() const { return ncol_; }

    // The main event: y = A * x
    void perform_op(const double* x_in, double* y_out) const;
};