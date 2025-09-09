/*
 * Exact genetic sequence alignment — CUDA baseline (first-match brute force)
 * - Dati compatti: sequence e patterns flatten su GPU
 * - Grid 2D: grid.x = #patterns, grid.y = blocks-per-pattern
 * - Filtro sul primo carattere + confronto byte-a-byte
 * - Early stop cooperativo nel blocco via atomicMin su best locale
 * - Risultato: primo indice di match per pattern (o NOT_FOUND)
 *
 * Build:
 *   nvcc -O3 -arch=sm_70 -Xcompiler -O3,-Wall align_cuda.cu -o align_cuda
 *
 * Esecuzione (stessi argomenti della sequenziale):
 *   ./align_cuda 1000000 0.25 0.25 0.25  200 80 10  200 80 10  400000 1000 M 123456
 */

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <sys/time.h>

#define NOT_FOUND     -1
#define CHECKSUM_MAX  65535

using u64 = unsigned long long;

/* -------------------- timing -------------------- */
static double cp_Wtime(){
    timeval tv; gettimeofday(&tv, nullptr);
    return tv.tv_sec + 1.0e-6 * tv.tv_usec;
}

/* -------------------- RNG / helpers (come sequenziale) -------------------- */
#include "rng.c"

static void generate_rng_sequence( rng_t *random, float prob_G, float prob_C, float prob_A,
                                   char *seq, unsigned long length) {
    for (unsigned long ind=0; ind<length; ind++ ) {
        double prob = rng_next( random );
        if( prob < prob_G ) seq[ind] = 'G';
        else if( prob < prob_C ) seq[ind] = 'C';
        else if( prob < prob_A ) seq[ind] = 'A';
        else seq[ind] = 'T';
    }
}

static void copy_sample_sequence( rng_t *random, char *sequence, unsigned long seq_length,
                                  unsigned long pat_samp_loc_mean, unsigned long pat_samp_loc_dev,
                                  char *pattern, unsigned long length) {
    unsigned long  location = (unsigned long)rng_next_normal( random, (double)pat_samp_loc_mean, (double)pat_samp_loc_dev );
    if ( location > seq_length - length ) location = seq_length - length;
    if ( location <= 0 ) location = 0;
    for (unsigned long ind=0; ind<length; ind++ )
        pattern[ind] = sequence[ind+location];
}

static char *pattern_allocate( rng_t *random,
                               unsigned long pat_rng_length_mean, unsigned long pat_rng_length_dev,
                               unsigned long seq_length, unsigned long *new_length ) {
    unsigned long length = (unsigned long)rng_next_normal( random, (double)pat_rng_length_mean, (double)pat_rng_length_dev );
    if ( length > seq_length ) length = seq_length;
    if ( length <= 0 ) length = 1;
    char *pattern = (char *)malloc( sizeof(char) * length );
    if ( pattern == NULL ) { fprintf(stderr,"\n-- Error allocating a pattern of size: %lu\n", length ); exit(EXIT_FAILURE); }
    *new_length = length;
    return pattern;
}

static void show_usage(const char *program_name){
    fprintf(stderr,"Usage: %s ", program_name );
    fprintf(stderr,"<seq_length> <prob_G> <prob_C> <prob_A> <pat_rng_num> <pat_rng_length_mean> <pat_rng_length_dev> "
                   "<pat_samples_num> <pat_samp_length_mean> <pat_samp_length_dev> <pat_samp_loc_mean> "
                   "<pat_samp_loc_dev> <pat_samp_mix:B|A|M> <long_seed>\n\n");
}

static void increment_matches( int pat, unsigned long *pat_found, unsigned long *pat_length, int *seq_matches ) {
    for (unsigned long ind=0; ind<pat_length[pat]; ind++) {
        unsigned long pos = pat_found[pat] + ind;
        if ( seq_matches[pos] == NOT_FOUND ) seq_matches[pos] = 0;
        else seq_matches[pos] ++;
    }
}

/* -------------------- CUDA helpers -------------------- */
#ifndef CUDA_CHECK
#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while(0)
#endif

#ifndef TPB
#define TPB 256
#endif

#ifndef BLOCKS_PER_PATTERN
#define BLOCKS_PER_PATTERN 8   // aumenta se hai poche pattern e sequenza lunga
#endif

/* confronto semplice (byte-a-byte) */
__device__ __forceinline__
bool match_at(const char* __restrict__ seq, const char* __restrict__ pat, u64 L){
    #pragma unroll 8
    for (u64 j=0; j<L; ++j){
        if (seq[j] != pat[j]) return false;
    }
    return true;
}

/*
 * grid:
 *  - grid.x = numPatterns
 *  - grid.y = blocksPerPattern (per parallelizzare gli start su più blocchi)
 * block.x = TPB
 *
 * d_found[p] esce con l'indice minimo del primo match, o ULLONG_MAX se nessuno.
 */
__global__ void find_first_match_kernel(
    const char* __restrict__ d_seq, u64 N,
    const char* __restrict__ d_pflat,
    const u64*  __restrict__ d_poff,
    const u64*  __restrict__ d_plen,
    u64*        __restrict__ d_found
){
    const int p = blockIdx.x;
    const u64 L = d_plen[p];
    if (L==0 || L > N) return;

    const u64 max_start = N - L;
    const char* __restrict__ pat = d_pflat + d_poff[p];
    const char head = pat[0];

    const u64 blocks_for_p      = (u64)gridDim.y;
    const u64 starts_per_block  = (max_start + 1 + blocks_for_p - 1) / blocks_for_p;
    const u64 start0            = (u64)blockIdx.y * starts_per_block;
    u64       start1            = start0 + starts_per_block;
    if (start1 > max_start + 1) start1 = max_start + 1;

    __shared__ u64 s_best;
    if (threadIdx.x==0) s_best = ULLONG_MAX;
    __syncthreads();

    for (u64 s = start0 + threadIdx.x; s < start1; s += blockDim.x){
        // lettura rilassata di s_best per early stop
        u64 best_now = s_best;
        if (s >= best_now) break;

        if (d_seq[s] != head) continue;
        if (match_at(d_seq + s, pat, L)){
            atomicMin(&s_best, s);
        }
    }
    __syncthreads();

    if (threadIdx.x==0 && s_best != ULLONG_MAX){
        atomicMin(&d_found[p], s_best);
    }
}

/* -------------------- MAIN -------------------- */
int main(int argc, char* argv[]){
    if (argc < 15) { show_usage(argv[0]); return 1; }

    unsigned long seq_length = atol(argv[1]);
    float prob_G = atof(argv[2]);
    float prob_C = atof(argv[3]);
    float prob_A = atof(argv[4]);
    if (prob_G + prob_C + prob_A > 1) { fprintf(stderr,"\n-- Error: Probabilities sum > 1\n\n"); return 1; }
    prob_C += prob_G;
    prob_A += prob_C;

    int pat_rng_num = atoi(argv[5]);
    unsigned long pat_rng_length_mean = atol(argv[6]);
    unsigned long pat_rng_length_dev  = atol(argv[7]);

    int pat_samp_num = atoi(argv[8]);
    unsigned long pat_samp_length_mean = atol(argv[9]);
    unsigned long pat_samp_length_dev  = atol(argv[10]);
    unsigned long pat_samp_loc_mean    = atol(argv[11]);
    unsigned long pat_samp_loc_dev     = atol(argv[12]);

    char pat_samp_mix = argv[13][0];
    if (pat_samp_mix!='B' && pat_samp_mix!='A' && pat_samp_mix!='M') {
        fprintf(stderr,"\n-- Error: pat_samp_mix must be B/A/M\n\n"); return 1;
    }
    unsigned long seed = atol(argv[14]);

    CUDA_CHECK(cudaSetDevice(0));

    /* Genera dati su host (come la sequenziale) */
    rng_t random = rng_new(seed);

    char *sequence = (char*)malloc(sizeof(char)*seq_length);
    if (!sequence){ fprintf(stderr,"Error allocating sequence\n"); return 1; }
    generate_rng_sequence(&random, prob_G, prob_C, prob_A, sequence, seq_length);

    const int pat_number = pat_rng_num + pat_samp_num;
    unsigned long *pat_length = (unsigned long*)malloc(sizeof(unsigned long)*pat_number);
    char **pattern = (char**)malloc(sizeof(char*)*pat_number);
    if (!pat_length || !pattern){ fprintf(stderr,"Error allocating pattern meta\n"); return 1; }

    enum { PAT_TYPE_NONE=0, PAT_TYPE_RNG=1, PAT_TYPE_SAMP=2 };
    char *pat_type = (char*)malloc(sizeof(char)*pat_number);
    if (!pat_type){ fprintf(stderr,"Error allocating pat_type\n"); return 1; }
    for (int i=0;i<pat_number;i++) pat_type[i]=PAT_TYPE_NONE;

    switch (pat_samp_mix) {
        case 'A':
            for (int i=0;i<pat_rng_num;i++) pat_type[i]=PAT_TYPE_RNG;
            for (int i=pat_rng_num;i<pat_number;i++) pat_type[i]=PAT_TYPE_SAMP; break;
        case 'B':
            for (int i=0;i<pat_samp_num;i++) pat_type[i]=PAT_TYPE_SAMP;
            for (int i=pat_samp_num;i<pat_number;i++) pat_type[i]=PAT_TYPE_RNG; break;
        default:
            if (pat_rng_num==0) for (int i=0;i<pat_number;i++) pat_type[i]=PAT_TYPE_SAMP;
            else if (pat_samp_num==0) for (int i=0;i<pat_number;i++) pat_type[i]=PAT_TYPE_RNG;
            else if (pat_rng_num < pat_samp_num) {
                int interval = pat_number / pat_rng_num;
                for (int i=0;i<pat_number;i++) pat_type[i] = ((i+1)%interval==0) ? PAT_TYPE_RNG : PAT_TYPE_SAMP;
            } else {
                int interval = pat_number / pat_samp_num;
                for (int i=0;i<pat_number;i++) pat_type[i] = ((i+1)%interval==0) ? PAT_TYPE_SAMP : PAT_TYPE_RNG;
            }
    }

    for (int i=0;i<pat_number;i++){
        if (pat_type[i]==PAT_TYPE_RNG){
            pattern[i] = pattern_allocate(&random, pat_rng_length_mean, pat_rng_length_dev, seq_length, &pat_length[i]);
            generate_rng_sequence(&random, prob_G, prob_C, prob_A, pattern[i], pat_length[i]);
        }else{
            pattern[i] = pattern_allocate(&random, pat_samp_length_mean, pat_samp_length_dev, seq_length, &pat_length[i]);
            copy_sample_sequence(&random, sequence, seq_length, pat_samp_loc_mean, pat_samp_loc_dev, pattern[i], pat_length[i]);
        }
    }
    free(pat_type);

    // flatten patterns
    unsigned long *pat_offset = (unsigned long*)malloc(sizeof(unsigned long)*pat_number);
    unsigned long total_pat_chars = 0;
    for (int i=0;i<pat_number;i++){ pat_offset[i]=total_pat_chars; total_pat_chars += pat_length[i]; }
    char *patterns_flat = (char*)malloc(sizeof(char)*total_pat_chars);
    for (int i=0;i<pat_number;i++){ memcpy(patterns_flat + pat_offset[i], pattern[i], pat_length[i]); free(pattern[i]); }
    free(pattern);

    /* -------------------- GPU alloc & copy -------------------- */
    char *d_seq=nullptr, *d_pflat=nullptr;
    u64 *d_poff=nullptr, *d_plen=nullptr, *d_found=nullptr;

    CUDA_CHECK(cudaMalloc(&d_seq,   sizeof(char)*seq_length));
    CUDA_CHECK(cudaMalloc(&d_pflat, sizeof(char)*total_pat_chars));
    CUDA_CHECK(cudaMalloc(&d_poff,  sizeof(u64)*pat_number));
    CUDA_CHECK(cudaMalloc(&d_plen,  sizeof(u64)*pat_number));
    CUDA_CHECK(cudaMalloc(&d_found, sizeof(u64)*pat_number));

    // host 64-bit copies of offsets/lengths
    u64 *pat_offset64 = (u64*)malloc(sizeof(u64)*pat_number);
    u64 *pat_length64 = (u64*)malloc(sizeof(u64)*pat_number);
    for (int i=0;i<pat_number;i++){ pat_offset64[i] = (u64)pat_offset[i]; pat_length64[i] = (u64)pat_length[i]; }

    // copy H2D
    CUDA_CHECK(cudaMemcpy(d_seq,   sequence,       sizeof(char)*seq_length,      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pflat, patterns_flat,  sizeof(char)*total_pat_chars, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_poff,  pat_offset64,   sizeof(u64)*pat_number,       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_plen,  pat_length64,   sizeof(u64)*pat_number,       cudaMemcpyHostToDevice));

    // init found to ULLONG_MAX
    u64 *init_found = (u64*)malloc(sizeof(u64)*pat_number);
    for (int i=0;i<pat_number;i++) init_found[i]=ULLONG_MAX;
    CUDA_CHECK(cudaMemcpy(d_found, init_found, sizeof(u64)*pat_number, cudaMemcpyHostToDevice));
    free(init_found);

    CUDA_CHECK(cudaDeviceSynchronize());
    double t0 = cp_Wtime();

    /* -------------------- kernel launch -------------------- */
    dim3 block(TPB);
    dim3 grid(pat_number, BLOCKS_PER_PATTERN);
    find_first_match_kernel<<<grid, block>>>(d_seq, (u64)seq_length, d_pflat, d_poff, d_plen, d_found);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double tcomp = cp_Wtime() - t0;

    /* -------------------- copy results back -------------------- */
    u64 *pat_found64 = (u64*)malloc(sizeof(u64)*pat_number);
    CUDA_CHECK(cudaMemcpy(pat_found64, d_found, sizeof(u64)*pat_number, cudaMemcpyDeviceToHost));

    // convert to unsigned long for CPU post-processing
    unsigned long *pat_found = (unsigned long*)malloc(sizeof(unsigned long)*pat_number);
    for (int p=0;p<pat_number;p++){
        pat_found[p] = (pat_found64[p] == ULLONG_MAX) ? (unsigned long)NOT_FOUND
                                                      : (unsigned long)pat_found64[p];
    }
    free(pat_found64);

    /* -------------------- post-processing (come sequenziale) -------------------- */
    int pat_matches = 0;
    unsigned long checksum_found = 0, checksum_matches = 0;

    int *seq_matches = (int*)malloc(sizeof(int)*seq_length);
    for (unsigned long i=0;i<seq_length;i++) seq_matches[i]=NOT_FOUND;

    for (int p=0; p<pat_number; ++p){
        if (pat_found[p] != (unsigned long)NOT_FOUND){
            ++pat_matches;
            checksum_found = (checksum_found + pat_found[p]) % CHECKSUM_MAX;
        }
    }
    for (int p=0; p<pat_number; ++p){
        if (pat_found[p] != (unsigned long)NOT_FOUND)
            increment_matches(p, pat_found, pat_length, seq_matches);
    }
    for (unsigned long i=0;i<seq_length;i++){
        if (seq_matches[i] != NOT_FOUND)
            checksum_matches = (checksum_matches + (unsigned long)seq_matches[i]) % CHECKSUM_MAX;
    }

    printf("\nTime: %lf\n", tcomp);
    printf("Result: %d, %lu, %lu\n\n", pat_matches, checksum_found, checksum_matches);

    /* -------------------- free -------------------- */
    free(seq_matches);
    free(pat_found);
    free(patterns_flat);
    free(pat_offset);
    free(pat_length);
    free(pat_offset64);
    free(pat_length64);
    free(sequence);

    cudaFree(d_seq); cudaFree(d_pflat); cudaFree(d_poff); cudaFree(d_plen); cudaFree(d_found);
    return 0;
}
