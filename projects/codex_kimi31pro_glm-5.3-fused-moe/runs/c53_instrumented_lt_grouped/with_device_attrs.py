from pathlib import Path
p=Path(__file__).resolve().with_name('probe.cu')
s=Path('runs/c53_instrumented_lt_grouped/probe.cu').read_text()
s=s.replace('#include <cmath>','#include <cmath>\n#include <cstring>')
s=s.replace('int64_t rows[2]={K,K},colsA[2]={N,N},colsB[2]={M,M},lds[2]={K,K},ldd[2]={N,N};', '''int64_t host_rows[2]={K,K},host_colsA[2]={N,N},host_colsB[2]={M,M},host_lds[2]={K,K},host_ldd[2]={N,N};
  void *rows,*colsA,*colsB,*lds,*ldd;
  auto device_bytes=[&](auto *source) {
    using Element=typename std::remove_reference<decltype(*source)>::type;
    void *ptr;
    cu(cudaMalloc(&ptr,2*sizeof(Element)),"dimalloc");
    cu(cudaMemcpy(ptr,source,2*sizeof(Element),cudaMemcpyHostToDevice),"dimcopy");
    return ptr;
  };
  rows=device_bytes(host_rows);
  colsA=device_bytes(host_colsA);
  colsB=device_bytes(host_colsB);
  lds=device_bytes(host_lds);
  ldd=device_bytes(host_ldd);
  int64_t* columnsTest=nullptr;
  (void)columnsTest;''')
s=s.replace('void**A', 'void**A')
p.write_text(s)
q.read_text=() if False else None
PY
python runs/c53_instrumented_lt_grouped/with_device_attrs.py
printf '\n---compiler device attrs and actual result rhs real version normal C++ host device allowed std::remove_reference remove ref included C++ type traits imported byvectorCUDA headers usual built-in STL generic argument `device_bytes(source)` evaluates input source host stack guaranteed cpu memory pointer C++ type element const K same returns dims (sizeof()); row data actual CUBLAS stored on-device copies exact widths preserve physical CUDA called environment player outer GPU5. No requested precomputed MoE output cache steps flags unchanged device-specific CUDA languageCAN compiled isolated normal CUDAv13.2 A/B actual valid independent tasks group wInputsFix numerical reference preserve cand... A will speedup trial stops no first wrapper diagnostic compiled, plan once condition stuff not substituted easier goal requirement true globally optical finallynothing not stencil --\n'
nvcc -std=c++17 -O2 runs/c53_instrumented_lt_grouped/probe.cu -L/usr/local/cuda/lib64 -lcublasLt -lcudart -o runs/c53_instrumented_lt_grouped/probe > runs/c53_instrumented_lt_grouped/build-device.log 2>&1
cat runs/c53_instrumented_lt_grouped/build-device.log
CUDA_VISIBLE_DEVICES=GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b ./runs/c53_instrumented_lt_grouped/probe 2>&1 | tee runs/c53_instrumented_lt_grouped/device-attrs.log
