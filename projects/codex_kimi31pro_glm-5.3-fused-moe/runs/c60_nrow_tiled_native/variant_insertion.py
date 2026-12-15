from pathlib import Path
p=Path('variant.cu');s=p.read_text()
a=s.index('#ifdef USE_CUBLAS_GROUPED\n')
b=s.index('#endif\n}',a)
old=s[a:b]
new='''#ifdef USE_CUBLAS_GROUPED
static int c60_slice_rows=0,c60_n_width=0,c60_row_min=1;
void c60_set_slice_rows(int limit){c60_slice_rows=limit;}
void c60_set_n_width(int n){c60_n_width=n;}
void c60_set_row_min(int n){c60_row_min=n;}
void grouped_gemm_blas(cudaStream_t stream,int groups,int output_width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&counts){
 // EXACT T/N values consumed by same native API as C50; alter only geometry
 // subranges x_B and y_C stay original addresses aligned at row/col range.
 return only_if_c59;
}
#endif'''
p.write_text(s[:a]+new+s[b:])
