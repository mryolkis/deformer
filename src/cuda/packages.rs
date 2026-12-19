//! Pinned NVIDIA redistribution archives. Only the listed shared libraries are extracted.
//! Windows hashes are from CUDA 12.1.1 and cuDNN 9.1.0 redist manifests.
//! Linux uses NVIDIA's wheels on PyPI as ZIP archives, without invoking Python.
use super::Package;

#[cfg(windows)]
pub(super) const PACKAGES: &[Package] = &[
    Package {
        name: "CUDA Runtime",
        url: "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.1.105-archive.zip",
        sha: "99b884fc761a4c8592f819a170947db2dff2cd26fafc350bd4dd3c2b4b9aaf19",
        size: 2388734,
        files: &["cudart64_12.dll"],
    },
    Package {
        name: "NVRTC",
        url: "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-12.1.105-archive.zip",
        sha: "7fa294726483b10815305fe1c07c9ceb23e048fc43bb459775eb68dee82d1a8f",
        size: 97082567,
        files: &["nvrtc-builtins64_121.dll", "nvrtc64_120_0.dll"],
    },
    Package {
        name: "cuBLAS",
        url: "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.1.3.1-archive.zip",
        sha: "c55de20432e3a2469de8cb3999b829f74441d00384e058b2dcfa1a65d8c280ef",
        size: 433280194,
        files: &["cublasLt64_12.dll", "cublas64_12.dll"],
    },
    Package {
        name: "cuFFT",
        url: "https://developer.download.nvidia.com/compute/cuda/redist/libcufft/windows-x86_64/libcufft-windows-x86_64-11.0.2.54-archive.zip",
        sha: "87cd7a4453a873d011210075bfedf76397ca08f29237354277b07076a9e057b3",
        size: 119758471,
        files: &["cufft64_11.dll"],
    },
    Package {
        name: "cuDNN",
        url: "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.1.0.70_cuda12-archive.zip",
        sha: "3083b5bf20b0b2b29305de088e0b2cdbb78b5190655a27e8a7c596e47042eedf",
        size: 669629858,
        files: &[
            "cudnn64_9.dll",
            "cudnn_graph64_9.dll",
            "cudnn_ops64_9.dll",
            "cudnn_adv64_9.dll",
            "cudnn_cnn64_9.dll",
            "cudnn_heuristic64_9.dll",
            "cudnn_engines_precompiled64_9.dll",
            "cudnn_engines_runtime_compiled64_9.dll",
        ],
    },
];

#[cfg(target_os = "linux")]
pub(super) const PACKAGES: &[Package] = &[
    Package {
        name: "CUDA Runtime",
        url: "https://files.pythonhosted.org/packages/eb/d5/c68b1d2cdfcc59e72e8a5949a37ddb22ae6cade80cd4a57a84d4c8b55472/nvidia_cuda_runtime_cu12-12.1.105-py3-none-manylinux1_x86_64.whl",
        sha: "6e258468ddf5796e25f1dc591a31029fa317d97a0a94ed93468fc86301d61e40",
        size: 823596,
        files: &["libcudart.so.12"],
    },
    Package {
        name: "NVRTC",
        url: "https://files.pythonhosted.org/packages/b6/9f/c64c03f49d6fbc56196664d05dba14e3a561038a81a638eeb47f4d4cfd48/nvidia_cuda_nvrtc_cu12-12.1.105-py3-none-manylinux1_x86_64.whl",
        sha: "339b385f50c309763ca65456ec75e17bbefcbbf2893f462cb8b90584cd27a1c2",
        size: 23671734,
        files: &["libnvrtc-builtins.so.12.1", "libnvrtc.so.12"],
    },
    Package {
        name: "cuBLAS",
        url: "https://files.pythonhosted.org/packages/37/6d/121efd7382d5b0284239f4ab1fc1590d86d34ed4a4a2fdb13b30ca8e5740/nvidia_cublas_cu12-12.1.3.1-py3-none-manylinux1_x86_64.whl",
        sha: "ee53ccca76a6fc08fb9701aa95b6ceb242cdaab118c3bb152af4e579af792728",
        size: 410594774,
        files: &["libcublasLt.so.12", "libcublas.so.12"],
    },
    Package {
        name: "cuFFT",
        url: "https://files.pythonhosted.org/packages/86/94/eb540db023ce1d162e7bea9f8f5aa781d57c65aed513c33ee9a5123ead4d/nvidia_cufft_cu12-11.0.2.54-py3-none-manylinux1_x86_64.whl",
        sha: "794e3948a1aa71fd817c3775866943936774d1c14e7628c74f6f7417224cdf56",
        size: 121635161,
        files: &["libcufft.so.11"],
    },
    Package {
        name: "cuDNN",
        url: "https://files.pythonhosted.org/packages/9f/fd/713452cd72343f682b1c7b9321e23829f00b842ceaedcda96e742ea0b0b3/nvidia_cudnn_cu12-9.1.0.70-py3-none-manylinux2014_x86_64.whl",
        sha: "165764f44ef8c61fcdfdfdbe769d687e06374059fbb388b6c89ecb0e28793a6f",
        size: 664752741,
        files: &[
            "libcudnn.so.9",
            "libcudnn_graph.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_adv.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_heuristic.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
        ],
    },
];
