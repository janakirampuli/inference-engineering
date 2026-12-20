#!/bin/bash
# CPU-only build of libk26.so, the C interface of kernel 26 and of the two cuBLAS calls (capi.cu), for dg_bench.py:
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun_dg.py --build "bash cuda/k26/build_capi.sh" --tag dgbuild
# The library goes to /root/runs/k26/bin on the runs volume.
set -u
cd /root
BIN=/root/runs/k26/bin; mkdir -p $BIN
rm -f $BIN/libk26.so
FLAGS="-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -I cuda"
nvcc $FLAGS -shared -Xcompiler -fPIC cuda/k26/capi.cu -o $BIN/libk26.so -L/usr/local/cuda/lib64 -lcublas -lcublasLt \
  -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml > /tmp/capi.log 2>&1
grep -E "rror|warning" /tmp/capi.log | head -40
if [ ! -f $BIN/libk26.so ]; then echo "build failed"; tail -20 /tmp/capi.log; exit 1; fi
echo "built libk26.so from cuda/k26"
# The machine code of the kernels in the library, to compare with the bench: the compiler writes the loops of the
# steps in a short or a long form, and the library is a compile of its own (see K26_PRIME in k26.cuh)
mkdir -p /root/runs/k26/sass
cuobjdump -sass $BIN/libk26.so > /root/runs/k26/sass/libk26.sass 2> /tmp/capi_sass.log
echo "machine code: $(grep -c "Function : " /root/runs/k26/sass/libk26.sass) functions, $(wc -c < /root/runs/k26/sass/libk26.sass) bytes"
head -3 /tmp/capi_sass.log
ldd $BIN/libk26.so | grep -E "cublas|cudart|libcuda" | sed -E 's/ \(0x[0-9a-f]+\)//'
nm -D --defined-only $BIN/libk26.so | grep -c " T k26c_"
python3 -c "import torch, deep_gemm; print('torch', torch.__version__, 'built for CUDA', torch.version.cuda, '| deep_gemm', deep_gemm.__version__)" 2>&1 | tail -3
