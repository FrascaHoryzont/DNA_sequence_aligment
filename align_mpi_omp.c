/*
 * Exact genetic sequence alignment - MPI + OpenMP (v4: zero data comms)
 *
 * Idea chiave:
 *  - Ogni rank MPI rigenera localmente SEQUENZA + PATTERN con lo stesso seed
 *    => dati identici su tutti i rank, zero broadcast/scatter dei dati.
 *  - Parallelismo OpenMP sul livello dei PATTERN (outer-OMP).
 *  - Ricerca interna: memchr per saltare alle sole posizioni candidate (1° char),
 *    poi memcmp per conferma; si ferma al PRIMO match (semantica della sequenziale).
 *  - Unica comunicazione: MPI_Gatherv degli indici trovati.
 */

#include <mpi.h>
#include <omp.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <sys/time.h>

#define NOT_FOUND     -1
#define CHECKSUM_MAX  65535

static double cp_Wtime(){
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1.0e-6 * tv.tv_usec;
}

/* RNG del docente */
#include "rng.c"

/* --- funzioni condivise con la sequenziale --- */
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
    if ( pattern == NULL ) { fprintf(stderr,"\n-- Error allocating pattern of size: %lu\n", length ); exit(EXIT_FAILURE); }
    *new_length = length;
    return pattern;
}

static void show_usage( char *program_name ) {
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

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int world_size=0, world_rank=0;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    /* OpenMP setup */
    omp_set_dynamic(0);
    omp_set_nested(1);
    #ifdef _OPENMP
    if (omp_get_max_active_levels() < 2) omp_set_max_active_levels(2);
    #endif

    /* Parse argomenti su TUTTI i rank */
    if (argc < 15) {
        if (world_rank==0) { fprintf(stderr, "\n-- Error: Not enough arguments\n\n"); show_usage(argv[0]); }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    unsigned long seq_length = atol(argv[1]);
    float prob_G = atof(argv[2]);
    float prob_C = atof(argv[3]);
    float prob_A = atof(argv[4]);
    if ( prob_G + prob_C + prob_A > 1 ) {
        if (world_rank==0) { fprintf(stderr, "\n-- Error: Probabilities sum > 1\n\n"); show_usage(argv[0]); }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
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
    if ( pat_samp_mix!='B' && pat_samp_mix!='A' && pat_samp_mix!='M') {
        if (world_rank==0) { fprintf(stderr, "\n-- Error: pat_samp_mix must be B/A/M\n\n"); show_usage(argv[0]); }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    unsigned long seed = atol(argv[14]);

    const int pat_number = pat_rng_num + pat_samp_num;

    /* --- Generazione LOCALE su ogni rank: sequenza + patterns --- */
    char *sequence = (char*) malloc(sizeof(char)*seq_length);
    if (!sequence) { fprintf(stderr,"\n-- Error allocating sequence (rank %d)\n", world_rank); MPI_Abort(MPI_COMM_WORLD,1); }

    rng_t random = rng_new(seed);
    generate_rng_sequence(&random, prob_G, prob_C, prob_A, sequence, seq_length);

    unsigned long *pat_length = (unsigned long*) malloc(sizeof(unsigned long)*pat_number);
    char **pattern_ptrs = (char**) malloc(sizeof(char*)*pat_number);
    if (!pat_length || !pattern_ptrs) { fprintf(stderr,"\n-- Error allocating patterns meta (rank %d)\n", world_rank); MPI_Abort(MPI_COMM_WORLD,1); }

    enum { PAT_TYPE_NONE=0, PAT_TYPE_RNG=1, PAT_TYPE_SAMP=2 };
    char *pat_type = (char*) malloc(sizeof(char)*pat_number);
    if (!pat_type) { fprintf(stderr,"\n-- Error allocating pat_type (rank %d)\n", world_rank); MPI_Abort(MPI_COMM_WORLD,1); }
    for (int i=0;i<pat_number;i++) pat_type[i]=PAT_TYPE_NONE;

    switch (pat_samp_mix) {
        case 'A':
            for (int i=0;i<pat_rng_num;i++) pat_type[i]=PAT_TYPE_RNG;
            for (int i=pat_rng_num;i<pat_number;i++) pat_type[i]=PAT_TYPE_SAMP;
            break;
        case 'B':
            for (int i=0;i<pat_samp_num;i++) pat_type[i]=PAT_TYPE_SAMP;
            for (int i=pat_samp_num;i<pat_number;i++) pat_type[i]=PAT_TYPE_RNG;
            break;
        default: {
            if (pat_rng_num==0) { for (int i=0;i<pat_number;i++) pat_type[i]=PAT_TYPE_SAMP; }
            else if (pat_samp_num==0) { for (int i=0;i<pat_number;i++) pat_type[i]=PAT_TYPE_RNG; }
            else if (pat_rng_num < pat_samp_num) {
                int interval = pat_number / pat_rng_num;
                for (int i=0;i<pat_number;i++) pat_type[i] = ((i+1)%interval==0) ? PAT_TYPE_RNG : PAT_TYPE_SAMP;
            } else {
                int interval = pat_number / pat_samp_num;
                for (int i=0;i<pat_number;i++) pat_type[i] = ((i+1)%interval==0) ? PAT_TYPE_SAMP : PAT_TYPE_RNG;
            }
        } break;
    }

    for (int i=0;i<pat_number;i++) {
        if (pat_type[i]==PAT_TYPE_RNG) {
            pattern_ptrs[i] = pattern_allocate(&random, pat_rng_length_mean, pat_rng_length_dev, seq_length, &pat_length[i]);
            generate_rng_sequence(&random, prob_G, prob_C, prob_A, pattern_ptrs[i], pat_length[i]);
        } else {
            pattern_ptrs[i] = pattern_allocate(&random, pat_samp_length_mean, pat_samp_length_dev, seq_length, &pat_length[i]);
            /* default: copia dal campione */
            copy_sample_sequence(&random, sequence, seq_length, pat_samp_loc_mean, pat_samp_loc_dev, pattern_ptrs[i], pat_length[i]);
        }
    }
    free(pat_type);

    /* flatten locale  */
    unsigned long *pat_offset = (unsigned long*) malloc(sizeof(unsigned long)*pat_number);
    unsigned long total_pat_chars = 0;
    for (int i=0;i<pat_number;i++) { pat_offset[i] = total_pat_chars; total_pat_chars += pat_length[i]; }
    char *patterns_flat = (char*) malloc(sizeof(char)*total_pat_chars);
    for (int i=0;i<pat_number;i++) {
        memcpy(patterns_flat + pat_offset[i], pattern_ptrs[i], pat_length[i]);
        free(pattern_ptrs[i]);
    }
    free(pattern_ptrs);

    /* partizione indici pattern */
    int *pat_counts = (int*) malloc(sizeof(int)*world_size);
    int *pat_displs = (int*) malloc(sizeof(int)*world_size);
    int base = pat_number / world_size, rem = pat_number % world_size;
    for (int r=0, off=0; r<world_size; ++r) {
        pat_counts[r] = base + (r < rem ? 1 : 0);
        pat_displs[r] = off;
        off += pat_counts[r];
    }
    int my_count = pat_counts[world_rank];
    int my_begin = pat_displs[world_rank];
    int my_end   = my_begin + my_count; /* opzionale; non usato direttamente */

    /* --- TIMER compute --- */
    MPI_Barrier(MPI_COMM_WORLD);
    double ttotal = cp_Wtime();

    /* compute: OMP sui pattern del blocco */
    unsigned long *pat_found_local = (unsigned long*) malloc(sizeof(unsigned long)*my_count);
    for (int j=0;j<my_count;j++) pat_found_local[j] = ULONG_MAX;

    #pragma omp parallel for schedule(dynamic,1)
    for (int j=0; j<my_count; ++j) {
        int p = my_begin + j;
        const unsigned long L = pat_length[p];
        if (L==0 || L > seq_length) { pat_found_local[j] = ULONG_MAX; continue; }

        const char * __restrict ppat = patterns_flat + pat_offset[p];
        const char head = ppat[0];

        /* limiti: [0 .. max_start] inclusi */
        unsigned long max_start = seq_length - L;
        size_t remain = (size_t)(max_start + 1);

        const char *pos = sequence;    /* inizio finestra corrente */
        while (remain > 0) {
            const void *f = memchr(pos, head, remain);   /* salta alle posizioni candidate */
            if (!f) { pat_found_local[j] = ULONG_MAX; break; }

            const unsigned long start = (unsigned long)((const char*)f - sequence);
            if (memcmp(sequence + start, ppat, (size_t)L) == 0) {
                pat_found_local[j] = start;              /* PRIMO match → stop */
                break;
            }
            /* avanza di 1 oltre la posizione trovata */
            size_t consumed = (size_t)((const char*)f - pos) + 1;
            pos    += consumed;
            remain -= consumed;
        }
    }

    /* Gather risultati su root (unica comunicazione) */
    unsigned long *pat_found_global = NULL;
    if (world_rank==0) pat_found_global = (unsigned long*) malloc(sizeof(unsigned long)*pat_number);

    MPI_Gatherv(pat_found_local, my_count, MPI_UNSIGNED_LONG,
                pat_found_global, pat_counts, pat_displs, MPI_UNSIGNED_LONG,
                0, MPI_COMM_WORLD);

    /* stop timer */
    MPI_Barrier(MPI_COMM_WORLD);
    ttotal = cp_Wtime() - ttotal;

    /* post-processing su root */
    if (world_rank==0) {
        int pat_matches = 0;
        unsigned long checksum_found = 0;
        unsigned long checksum_matches = 0;

        int *seq_matches = (int*) malloc(sizeof(int)*seq_length);
        for (unsigned long i=0;i<seq_length;i++) seq_matches[i] = NOT_FOUND;

        for (int p=0; p<pat_number; ++p) {
            if (pat_found_global[p] != ULONG_MAX) {
                ++pat_matches;
                checksum_found = (checksum_found + pat_found_global[p]) % CHECKSUM_MAX;
            }
        }

        unsigned long *pat_found_ul = (unsigned long*) malloc(sizeof(unsigned long)*pat_number);
        for (int p=0;p<pat_number;p++) {
            pat_found_ul[p] = (pat_found_global[p] == ULONG_MAX) ? (unsigned long)NOT_FOUND : pat_found_global[p];
        }
        for (int p=0;p<pat_number;p++) {
            if (pat_found_ul[p] != (unsigned long)NOT_FOUND) {
                increment_matches(p, pat_found_ul, pat_length, seq_matches);
            }
        }
        for (unsigned long i=0;i<seq_length;i++) {
            if (seq_matches[i] != NOT_FOUND)
                checksum_matches = (checksum_matches + (unsigned long)seq_matches[i]) % CHECKSUM_MAX;
        }

        printf("\nTime: %lf\n", ttotal);
        printf("Result: %d, %lu, %lu\n\n", pat_matches, checksum_found, checksum_matches);

        free(pat_found_ul);
        free(seq_matches);
    }

    /* free */
    free(pat_found_local);
    if (world_rank==0) free(pat_found_global);

    free(patterns_flat);
    free(pat_offset);
    free(pat_length);
    free(sequence);

    free(pat_counts);
    free(pat_displs);

    MPI_Finalize();
    return 0;
}
