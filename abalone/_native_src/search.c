/* Applies moves and runs the native alpha-beta search with iterative deepening. */
#include "common.h"

#ifndef NDEBUG
#include <assert.h>
#endif

typedef struct {
    const BoardState *board;
    NativeMove *ordered_root;
    int player;
    int opponent;
    int max_quiescence_depth;
    int root_remaining_game_moves;
    int tie_break_lexicographic;
    uint64_t key;
} RootSearch;

static int32_t g_root_threads_override;
static unsigned int g_search_features = SEARCH_DEFAULT_FEATURES;

void
set_search_features(unsigned int features)
{
    g_search_features = features;
}

unsigned int
get_search_features(void)
{
    return g_search_features;
}

#ifdef ABALONE_SINGLE_THREADED
/* A search on one thread has no team, so the compiler drops everything that depends on it. */
#define TEAM(ctx) ((struct LazyShare *) NULL)
typedef int RootMutex;
#else
#define TEAM(ctx) ((ctx)->share)
#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

#ifdef _WIN32
typedef HANDLE RootWorkerHandle;
typedef CRITICAL_SECTION RootMutex;
typedef CONDITION_VARIABLE RootCondition;
#else
typedef pthread_t RootWorkerHandle;
typedef pthread_mutex_t RootMutex;
typedef pthread_cond_t RootCondition;
#endif
#endif

/* Progress of the threads that search one root. Finished depths are handed to the main thread
 * so it never repeats one a helper already proved; jump interrupts it when that happens. */
typedef struct LazyShare {
    RootMutex *mutex;
    volatile int32_t jump;
    int main_depth;
    volatile int32_t best_depth;
    uint16_t best_move_id;
    double best_score;
    double scores[2];           /* last finished score of each depth parity */
    int score_depth[2];
} LazyShare;

#ifndef ABALONE_SINGLE_THREADED
typedef struct RootSearchThreadPool RootSearchThreadPool;

typedef struct {
    RootWorkerHandle handle;
    RootSearchThreadPool *pool;
    SearchContext ctx;
    int started;
} RootSearchWorker;

struct RootSearchThreadPool {
    RootMutex mutex;
    RootCondition work_available;
    RootCondition work_finished;
    int sync_ready;
    int stop;
    uint64_t generation;
    uint64_t search_id;
    int finished_workers;
    int next_job_index;
    int end_job_index;
    int status;
    int jobs_remaining;
    int best_index;
    double best_score;
    uint64_t nodes;
    volatile int32_t proof_complete;
    RootSearch root;
    int depth;
    int requested_depth;
    double deadline_at;
    const double *weights;
    TTTable tt_seed_snapshot;
    const TTTable *tt_seed;
    /* Every job starts from this state and probes against this fixed incumbent, so a move's
     * result does not depend on which worker ran it or what that worker searched before. */
    int16_t history_seed[3][MOVE_CATALOG_CAPACITY];
    int start_index;
    double start_score;
    int worker_count;
    RootSearchWorker *workers;
    /* Lazy SMP state: helpers search the whole root until lazy_stop is raised. */
    int lazy_mode;
    volatile int32_t lazy_stop;
    struct SharedTT *shared_tt;
    const NativeMove *lazy_moves;
    int lazy_count;
    LazyShare lazy_share;
    int lazy_share_on;
};

static RootSearchThreadPool g_root_pool;
static int g_root_pool_busy;
#ifdef _WIN32
static SRWLOCK g_owner_lock = SRWLOCK_INIT;
#else
static pthread_mutex_t g_owner_lock = PTHREAD_MUTEX_INITIALIZER;
#endif

/* Initializes the cross-platform mutex used by the root worker pool. */
static int
root_mutex_init(RootMutex *mutex)
{
#ifdef _WIN32
    InitializeCriticalSection(mutex);
    return 1;
#else
    return pthread_mutex_init(mutex, NULL) == 0;
#endif
}

/* Releases the cross-platform mutex used by the root worker pool. */
static void
root_mutex_destroy(RootMutex *mutex)
{
#ifdef _WIN32
    DeleteCriticalSection(mutex);
#else
    pthread_mutex_destroy(mutex);
#endif
}

/* Acquires the cross-platform mutex used by the root worker pool. */
static void
root_mutex_lock(RootMutex *mutex)
{
#ifdef _WIN32
    EnterCriticalSection(mutex);
#else
    pthread_mutex_lock(mutex);
#endif
}

/* Releases the cross-platform mutex used by the root worker pool. */
static void
root_mutex_unlock(RootMutex *mutex)
{
#ifdef _WIN32
    LeaveCriticalSection(mutex);
#else
    pthread_mutex_unlock(mutex);
#endif
}

/* Initializes the condition variables used by the root worker pool. */
static void
root_condition_init(RootCondition *condition)
{
#ifdef _WIN32
    InitializeConditionVariable(condition);
#else
    pthread_cond_init(condition, NULL);
#endif
}

/* Releases the condition variables used by the root worker pool. */
static void
root_condition_destroy(RootCondition *condition)
{
#ifdef _WIN32
    (void) condition;
#else
    pthread_cond_destroy(condition);
#endif
}

/* Waits for either new work or worker completion within the root worker pool. */
static void
root_condition_wait(RootCondition *condition, RootMutex *mutex)
{
#ifdef _WIN32
    SleepConditionVariableCS(condition, mutex, INFINITE);
#else
    pthread_cond_wait(condition, mutex);
#endif
}

/* Wakes every waiter on a root worker pool condition variable. */
static void
root_condition_broadcast(RootCondition *condition)
{
#ifdef _WIN32
    WakeAllConditionVariable(condition);
#else
    pthread_cond_broadcast(condition);
#endif
}
#endif

/* Returns the machine's logical hardware concurrency. */
#ifndef ABALONE_SINGLE_THREADED
static unsigned int
hardware_thread_count(void)
{
#ifdef _WIN32
    SYSTEM_INFO system_info;
    GetSystemInfo(&system_info);
    return system_info.dwNumberOfProcessors > 0 ? system_info.dwNumberOfProcessors : 1U;
#else
    long cpu_count = sysconf(_SC_NPROCESSORS_ONLN);
    return cpu_count > 0 ? (unsigned int) cpu_count : 1U;
#endif
}
#endif

void
set_native_root_threads_override(int count)
{
    int32_t value = count > 0 ? count : 0;
#if defined(ABALONE_SINGLE_THREADED)
    g_root_threads_override = value;
#elif defined(_WIN32)
    InterlockedExchange((volatile LONG *) &g_root_threads_override, (LONG) value);
#else
    __atomic_store_n(&g_root_threads_override, value, __ATOMIC_RELAXED);
#endif
}

/* Reads an optional environment override for root worker count. */
static int
configured_root_worker_count(void)
{
    int configured;

#if defined(ABALONE_SINGLE_THREADED)
    configured = g_root_threads_override;
#elif defined(_WIN32)
    configured = (int) InterlockedCompareExchange((volatile LONG *) &g_root_threads_override, 0, 0);
#else
    configured = __atomic_load_n(&g_root_threads_override, __ATOMIC_RELAXED);
#endif
    if (configured > 0) {
        return configured;
    }

#ifdef _MSC_VER
    {
        char *value = NULL;
        if (_dupenv_s(&value, NULL, "ABALONE_NATIVE_ROOT_THREADS") == 0 && value != NULL) {
            configured = atoi(value);
        }
        free(value);
    }
#else
    {
        const char *value = getenv("ABALONE_NATIVE_ROOT_THREADS");
        configured = value != NULL ? atoi(value) : 0;
    }
#endif
    return configured > 0 ? configured : 0;
}

/* The Wasm build preallocates this many pthreads, and growing the pool from a worker can stall.
 * Keep the cap equal to POOL_SIZE in scripts/build_wasm.py. */
#ifdef __EMSCRIPTEN__
#define ROOT_WORKER_DEFAULT_CAP 15
#else
#define ROOT_WORKER_DEFAULT_CAP 32
#endif

/* Caps root-search worker count to remaining root moves using either an env override or default. */
static int
resolve_root_worker_count_with_cpu_count(int legal_count, unsigned int cpu_count)
{
    int remaining_root_moves = legal_count - 1;
    int max_workers;
    int configured_workers = configured_root_worker_count();

    if (remaining_root_moves <= 0 || cpu_count <= 1U) {
        return 0;
    }

    if (configured_workers > 0) {
        max_workers = configured_workers;
    } else {
        max_workers = (int) cpu_count - 1;
        if (max_workers > ROOT_WORKER_DEFAULT_CAP) {
            max_workers = ROOT_WORKER_DEFAULT_CAP;
        } else if (max_workers < 0) {
            max_workers = 0;
        }
    }
    return remaining_root_moves < max_workers ? remaining_root_moves : max_workers;
}

/* A completed deeper proof can interrupt the coordinator's shallower search. */
static int
search_signal_set(const volatile int32_t *signal)
{
    if (signal == NULL) {
        return 0;
    }
#if defined(ABALONE_SINGLE_THREADED)
    return *signal != 0;
#elif defined(_WIN32)
    return InterlockedCompareExchange((volatile LONG *) signal, 0, 0) != 0;
#else
    return __atomic_load_n(signal, __ATOMIC_ACQUIRE) != 0;
#endif
}

#ifndef ABALONE_SINGLE_THREADED
static void
set_search_signal(volatile int32_t *signal, int32_t value)
{
#ifdef _WIN32
    InterlockedExchange((volatile LONG *) signal, (LONG) value);
#else
    __atomic_store_n(signal, value, __ATOMIC_RELEASE);
#endif
}
#endif

/* Internal test hook that resolves root worker count with a caller-supplied CPU count. */
int
debug_resolve_root_worker_count(int legal_count, unsigned int cpu_count)
{
    return resolve_root_worker_count_with_cpu_count(legal_count, cpu_count);
}

/* Advances an optional move budget while preserving -1 as "unlimited". */
static int
next_remaining_game_moves(int remaining_game_moves)
{
    if (remaining_game_moves < 0) {
        return -1;
    }
    if (remaining_game_moves == 0) {
        return 0;
    }
    return remaining_game_moves - 1;
}

/* Allocates an empty transposition table with power-of-two capacity. */
#if ABALONE_TT_MAX_ENTRIES == 0 || (ABALONE_TT_MAX_ENTRIES & (ABALONE_TT_MAX_ENTRIES - 1)) != 0
#error ABALONE_TT_MAX_ENTRIES must be a positive power of two
#endif
static int
tt_init_limited(TTTable *table, size_t capacity, size_t limit)
{
    TTEntry *entries;
    size_t actual_capacity = 1;
    if (limit == 0 || limit > ABALONE_TT_MAX_ENTRIES) {
        limit = ABALONE_TT_MAX_ENTRIES;
    }
    if (capacity > limit) {
        capacity = limit;
    }
    while (actual_capacity < capacity) {
        actual_capacity <<= 1;
    }
    entries = (TTEntry *) calloc(actual_capacity, sizeof(TTEntry));
    if (entries == NULL) {
        return 0;
    }
    table->entries = entries;
    table->capacity = actual_capacity;
    table->size = 0;
    table->limit = limit;
    return 1;
}

static int
tt_init(TTTable *table, size_t capacity)
{
    return tt_init_limited(table, capacity, ABALONE_TT_MAX_ENTRIES);
}

/* Clones an existing transposition table so worker threads inherit prior search state. */
#ifndef ABALONE_SINGLE_THREADED
static int
tt_clone(TTTable *table, const TTTable *source)
{
    size_t bytes;

    table->entries = NULL;
    table->capacity = 0;
    table->size = 0;
    if (source == NULL || source->capacity == 0 || source->entries == NULL) {
        return tt_init(table, 1024U);
    }

    bytes = sizeof(TTEntry) * source->capacity;
    table->entries = (TTEntry *) malloc(bytes);
    if (table->entries == NULL) {
        return 0;
    }
    memcpy(table->entries, source->entries, bytes);
    table->capacity = source->capacity;
    table->size = source->size;
    table->limit = source->limit;
    return 1;
}
#endif

/* Releases all transposition-table storage. */
static void
tt_free(TTTable *table)
{
    free(table->entries);
    table->entries = NULL;
    table->capacity = 0;
    table->size = 0;
}

/* Finds an existing transposition-table entry for the given key. */
static const TTEntry *
tt_lookup(const TTTable *table, uint64_t key)
{
    size_t idx;
    size_t probes;
    if (table->capacity == 0) {
        return NULL;
    }
    idx = (size_t) ((key ^ (key >> 32)) & (table->capacity - 1));
    probes = table->capacity >= table->limit ? TT_CAPPED_PROBE_WINDOW : table->capacity;
    while (probes-- > 0 && table->entries[idx].used) {
        if (table->entries[idx].key == key) {
            return &table->entries[idx];
        }
        idx = (idx + 1) & (table->capacity - 1);
    }
    return NULL;
}

/* Probes a worker-local table and then its read-only seed snapshot. */
static const TTEntry *
tt_lookup_seeded(const SearchContext *ctx, uint64_t key)
{
    const TTEntry *local_entry = tt_lookup(&ctx->tt, key);
    const TTEntry *seed_entry = NULL;

    if (ctx->tt_seed != NULL) {
        seed_entry = tt_lookup(ctx->tt_seed, key);
    }
    if (local_entry == NULL) {
        return seed_entry;
    }
    if (seed_entry == NULL) {
        return local_entry;
    }
    return local_entry->depth >= seed_entry->depth ? local_entry : seed_entry;
}

/* Uses the same probe window for new entries and entries migrated by a rehash. */
static TTEntry *
tt_store_slot(TTTable *table, uint64_t key)
{
    size_t mask = table->capacity - 1;
    size_t idx = (size_t) ((key ^ (key >> 32)) & mask);
    unsigned int probes = TT_CAPPED_PROBE_WINDOW;
    TTEntry *victim = &table->entries[idx];

    if (table->capacity < table->limit) {
        while (table->entries[idx].used && table->entries[idx].key != key) {
            idx = (idx + 1) & mask;
        }
        return &table->entries[idx];
    }

    while (probes-- > 0) {
        TTEntry *entry = &table->entries[idx];
        if (!entry->used || entry->key == key) {
            return entry;
        }
        if (entry->depth < victim->depth ||
                (entry->depth == victim->depth && victim->flag == EXACT && entry->flag != EXACT)) {
            victim = entry;
        }
        idx = (idx + 1) & mask;
    }
    return victim;
}

/* Rebuilds the transposition table at a larger capacity. */
static int
tt_rehash(TTTable *table, size_t new_capacity)
{
    TTTable replacement;
    size_t idx;
    if (!tt_init_limited(&replacement, new_capacity, table->limit)) {
        return 0;
    }
    for (idx = 0; idx < table->capacity; ++idx) {
        if (table->entries[idx].used) {
            TTEntry *slot = tt_store_slot(&replacement, table->entries[idx].key);
            replacement.size += !slot->used;
            *slot = table->entries[idx];
        }
    }
    tt_free(table);
    *table = replacement;
    return 1;
}

/* Stores or replaces a transposition-table entry for the supplied key. */
static int
tt_store(TTTable *table, uint64_t key, int depth, double value, uint8_t flag, const NativeMove *move)
{
    TTEntry *slot = tt_store_slot(table, key);
    if (!slot->used && table->capacity < table->limit &&
            (table->size + 1) * 10 >= table->capacity * 7) {
        if (!tt_rehash(table, table->capacity << 1)) {
            return 0;
        }
        slot = tt_store_slot(table, key);
    }
    table->size += !slot->used;
    slot->used = 1;
    slot->key = key;
    slot->depth = depth;
    slot->value = value;
    slot->flag = flag;
    slot->move_id = move->id;
    return 1;
}

/* Builds the transposition key for a board, side, search mode, and move budget. */
static uint64_t
tt_key_for_state(const BoardState *board, int to_move, int mode, int remaining_game_moves)
{
    uint64_t key = board->zhash ^ g_side_zobrist[to_move];
    if (mode == TT_MODE_QUIESCENCE) {
        key ^= 0xa9519d31bb7d1a31ULL;
    }
    if (remaining_game_moves >= 0) {
        key ^= remaining_game_moves < BUDGET_HASH_SIZE ? g_budget_hash[remaining_game_moves] :
            mix_hash64((uint64_t) remaining_game_moves + 2ULL);
    }
    return key;
}

/* A repeat restriction applies only on this turn. When the move limit is
 * absent or too far away to affect the search, a cycle can reach the same
 * position with all its moves legal. Keep that lookup separate from the
 * restricted root, while still sharing the root hint between helpers. */
static uint64_t
tt_key_for_root(const BoardState *board, int player, int remaining, int restricted)
{
    uint64_t key = tt_key_for_state(board, player, TT_MODE_FULL, remaining);
    return restricted && remaining < 0 ? key ^ 0x6ec249cef73b98bdULL : key;
}

struct LazyShare;

/* Deep timed searches go two plies at a time from here. Odd and even depths see different last
 * movers, so the depth two back is the better guide and the one between is mostly extra work:
 * leaving it out reached depth 20 with a third fewer nodes and played equally well. */
#define TWO_PLY_FROM 8

static int
next_depth(const SearchContext *ctx, int depth, int requested_depth)
{
    return (ctx->features & SEARCH_DEEP_TIMED) && depth >= TWO_PLY_FROM && depth + 2 <= requested_depth ?
        depth + 2 : depth + 1;
}

/* Moves being searched right now, one tag per slot. A thread puts off a move another one has
 * claimed. A lost or stale tag only costs time: put-off moves are still searched at the end. */
#define CLAIM_SLOTS (1U << 16)
#define CLAIM_MIN_DEPTH 4
static volatile uint64_t g_claims[CLAIM_SLOTS];

static uint64_t
claim_tag(uint64_t key, int depth)
{
    return mix_hash64(key + (uint64_t) depth * 0x9e3779b97f4a7c15ULL) | 1ULL;
}

static void
release_claim(uint64_t claim)
{
    if (claim != 0) {
        g_claims[claim >> 48] = 0;
    }
}

/* Claims or releases state that outlives one search. Returns whether it was already taken. */
static int
exchange_busy(int *flag, int busy)
{
    int was_busy;
#if defined(ABALONE_SINGLE_THREADED)
    was_busy = *flag;
    *flag = busy;
#elif defined(_WIN32)
    AcquireSRWLockExclusive(&g_owner_lock);
    was_busy = *flag;
    *flag = busy;
    ReleaseSRWLockExclusive(&g_owner_lock);
#else
    root_mutex_lock(&g_owner_lock);
    was_busy = *flag;
    *flag = busy;
    root_mutex_unlock(&g_owner_lock);
#endif
    return was_busy;
}

/* Lockless table shared by Lazy SMP threads. Each slot stores key ^ data0 ^ data1, so a read
 * that races a write fails the key check and counts as a miss. data1 packs depth (16 bits),
 * move id (16), flag (8) and the search generation (24). Generation 0 marks an empty slot.
 *
 * Deep timed searches keep the table between turns: two plies later, much of the tree is
 * already searched. Every key is mixed with a salt for the root player, preset, network and
 * settings, so only a search that would score a position the same way can match its entry. */
typedef struct {
    volatile uint64_t check;
    volatile uint64_t data0;
    volatile uint64_t data1;
} SharedTTEntry;

#define SHARED_TT_ENTRIES ((size_t) ABALONE_TT_MAX_ENTRIES)
#define SHARED_TT_WAYS (SHARED_TT_ENTRIES < 4U ? SHARED_TT_ENTRIES : 4U)
/* One search thread uses the same table with a smaller working set (24 MiB
 * native, 12 MiB in the single-threaded browser build). */
#define SOLO_TT_ENTRIES (SHARED_TT_ENTRIES < (1U << 20) ? SHARED_TT_ENTRIES : (size_t) (1U << 20))
/* Depth an entry loses per later search when the bucket needs a victim. */
#define SHARED_TT_AGE 2

/* The checksum rejects a mixed snapshot, but each individual word still needs
 * an atomic access. MSVC x64 has atomic aligned 64-bit loads and stores. */
static inline uint64_t
shared_load(const volatile uint64_t *word)
{
#if defined(ABALONE_SINGLE_THREADED) || (defined(_MSC_VER) && defined(_M_X64))
    return *word;
#elif defined(_MSC_VER)
    return (uint64_t) InterlockedCompareExchange64((volatile LONG64 *) word, 0, 0);
#else
    return __atomic_load_n(word, __ATOMIC_RELAXED);
#endif
}

static inline void
shared_store(volatile uint64_t *word, uint64_t value)
{
#if defined(ABALONE_SINGLE_THREADED) || (defined(_MSC_VER) && defined(_M_X64))
    *word = value;
#elif defined(_MSC_VER)
    InterlockedExchange64((volatile LONG64 *) word, (LONG64) value);
#else
    __atomic_store_n(word, value, __ATOMIC_RELAXED);
#endif
}

typedef struct SharedTT {
    SharedTTEntry *entries;
    size_t bucket_mask;
    uint32_t generation;
    uint64_t salt;
    uint64_t history_salt; /* the search that left this move history */
    int16_t history[3][MOVE_CATALOG_CAPACITY];
} SharedTT;

/* Kept between single-threaded deep timed searches, one caller at a time. */
static SharedTT g_solo_tt;
static int g_solo_tt_busy;

static uint64_t
shared_pack(int depth, uint16_t move_id, uint8_t flag, uint32_t generation)
{
    return (uint64_t) (uint16_t) (int16_t) depth | ((uint64_t) move_id << 16) |
        ((uint64_t) flag << 32) | ((uint64_t) (generation & 0xFFFFFFU) << 40);
}

static size_t
shared_tt_bucket(const SharedTT *table, uint64_t salted_key)
{
    return ((size_t) (salted_key ^ (salted_key >> 32)) & table->bucket_mask) * SHARED_TT_WAYS;
}

static int
shared_tt_lookup(const SharedTT *table, uint64_t key, TTEntry *out)
{
    uint64_t salted = key ^ table->salt;
    const SharedTTEntry *bucket = &table->entries[shared_tt_bucket(table, salted)];
    unsigned int way;
    for (way = 0; way < SHARED_TT_WAYS; ++way) {
        uint64_t data0 = shared_load(&bucket[way].data0);
        uint64_t data1 = shared_load(&bucket[way].data1);
        uint64_t check = shared_load(&bucket[way].check);
        if ((check ^ data0 ^ data1) == salted && (data1 >> 40) != 0) {
            out->key = key;
            memcpy(&out->value, &data0, sizeof(double));
            out->depth = (int16_t) (uint16_t) (data1 & 0xFFFFU);
            out->move_id = (uint16_t) ((data1 >> 16) & 0xFFFFU);
            out->flag = (uint8_t) ((data1 >> 32) & 0xFFU);
            out->used = 1;
            return 1;
        }
    }
    return 0;
}

/* Replaces the same key, else an empty slot, else the shallowest entry after aging. */
static void
shared_tt_store(SharedTT *table, uint64_t key, int depth, double value, uint8_t flag, uint16_t move_id)
{
    uint64_t salted = key ^ table->salt;
    SharedTTEntry *bucket = &table->entries[shared_tt_bucket(table, salted)];
    SharedTTEntry *victim = NULL;
    int victim_depth = INT32_MAX;
    uint64_t data0;
    uint64_t data1;
    unsigned int way;
    for (way = 0; way < SHARED_TT_WAYS; ++way) {
        uint64_t slot0 = shared_load(&bucket[way].data0);
        uint64_t slot1 = shared_load(&bucket[way].data1);
        uint64_t check = shared_load(&bucket[way].check);
        uint32_t generation = (uint32_t) (slot1 >> 40);
        int slot_depth = (int16_t) (uint16_t) (slot1 & 0xFFFFU);
        if (generation == 0) {
            slot_depth = INT32_MIN;
        } else if ((check ^ slot0 ^ slot1) == salted) {
            /* A helper may still be probing an earlier iteration. Don't let its
             * shallow cutoff displace a deeper result for the same position. */
            if (slot_depth > depth && flag != EXACT) {
                return;
            }
            victim = &bucket[way];
            break;
        } else {
            uint32_t age = (table->generation - generation) & 0xFFFFFFU;
            slot_depth -= SHARED_TT_AGE * (int) (age < 1024U ? age : 1024U);
        }
        if (slot_depth < victim_depth) {
            victim = &bucket[way];
            victim_depth = slot_depth;
        }
    }
    memcpy(&data0, &value, sizeof(double));
    data1 = shared_pack(depth, move_id, flag, table->generation);
    shared_store(&victim->data0, data0);
    shared_store(&victim->data1, data1);
    shared_store(&victim->check, salted ^ data0 ^ data1);
}

/* Starts a new search, allocating the table on first use. Without keep, the search gets a
 * salt of its own and cannot see earlier entries. */
static int
shared_tt_begin(SharedTT *table, size_t capacity, const RootSearch *root, const double *weights, int keep)
{
    uint64_t salt;
    int index;
    if (table->entries == NULL) {
        table->entries = (SharedTTEntry *) calloc(capacity, sizeof(SharedTTEntry));
        if (table->entries == NULL) {
            return 0;
        }
        table->bucket_mask = capacity / SHARED_TT_WAYS - 1U;
    }
    table->generation = (table->generation + 1U) & 0xFFFFFFU;
    if (table->generation == 0) {
        table->generation = 1;
    }
    salt = mix_hash64(nnue_fingerprint(weights) ^ ((uint64_t) g_search_features << 32) ^
        ((uint64_t) (unsigned int) root->max_quiescence_depth << 8) ^
        (uint64_t) (root->player * 2 + (root->tie_break_lexicographic != 0)));
    for (index = 0; index < FEATURE_COUNT; ++index) {
        uint64_t bits;
        memcpy(&bits, &weights[index], sizeof(bits));
        salt = mix_hash64(salt ^ bits);
    }
    table->salt = keep && (g_search_features & SEARCH_KEEP_TABLE) ? salt : mix_hash64(salt ^ table->generation);
    return 1;
}

#ifndef ABALONE_SINGLE_THREADED
static void
shared_tt_free(SharedTT *table)
{
    free(table->entries);
    table->entries = NULL;
}
#endif

/* The returned entry is valid until the next lookup on this context. */
static const TTEntry *
ctx_tt_lookup(SearchContext *ctx, uint64_t key)
{
    if (ctx->shared_tt != NULL) {
        return shared_tt_lookup(ctx->shared_tt, key, &ctx->probe) ? &ctx->probe : NULL;
    }
    return tt_lookup_seeded(ctx, key);
}

/* Starts loading the slot a child will probe, so the miss overlaps the work before it. */
static inline void
ctx_tt_prefetch(const SearchContext *ctx, const BoardState *child, int to_move, int mode, int remaining_game_moves)
{
    uint64_t key = tt_key_for_state(child, to_move, mode, remaining_game_moves);
    const char *address;
    if (ctx->shared_tt != NULL) {
        address = (const char *) &ctx->shared_tt->entries[shared_tt_bucket(ctx->shared_tt, key ^ ctx->shared_tt->salt)];
    } else if (ctx->tt.capacity != 0) {
        address = (const char *) &ctx->tt.entries[(size_t) (key ^ (key >> 32)) & (ctx->tt.capacity - 1)];
    } else {
        return;
    }
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(address, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(address);
#else
    (void) address;
#endif
}

static int
ctx_tt_store(SearchContext *ctx, uint64_t key, int depth, double value, uint8_t flag, const NativeMove *move)
{
    if (ctx->shared_tt != NULL) {
        shared_tt_store(ctx->shared_tt, key, depth, value, flag, move->id);
        return 1;
    }
    return tt_store(&ctx->tt, key, depth, value, flag, move);
}

volatile int32_t g_cancel_search;

/* Checks whether the active search deadline has been reached. */
static int
deadline_reached(const SearchContext *ctx)
{
    return search_signal_set(ctx->stop_signal) || search_signal_set(&g_cancel_search) ||
        (ctx->deadline_at >= 0.0 && monotonic_seconds() >= ctx->deadline_at);
}

/* Reports whether a player has already secured the sixth capture. */
static int
player_has_terminal_win(const BoardState *board, int player)
{
    return (board->winners & (1U << player)) != 0;
}

/* Reports whether either side has already reached a game-ending state. */
static int
is_terminal_position(const BoardState *board)
{
    return player_has_terminal_win(board, BLACK) || player_has_terminal_win(board, WHITE);
}

/* Returns a forced terminal score, preferring faster wins and slower losses. */
static int
terminal_value(const BoardState *board, int root_player, int depth_remaining, double *out_value)
{
    int opponent = root_player == BLACK ? WHITE : BLACK;
    double depth_bonus = depth_remaining > 0 ? (double) depth_remaining : 0.0;

    if (player_has_terminal_win(board, root_player)) {
        *out_value = TERMINAL_SCORE + depth_bonus;
        return 1;
    }
    if (player_has_terminal_win(board, opponent)) {
        *out_value = -TERMINAL_SCORE - depth_bonus;
        return 1;
    }
    return 0;
}

/* At the move limit the capture lead decides the game, and only a six-capture win counts for more.
 * The evaluation still ranks positions with the same result. */
static double
limit_value(const BoardState *board, int root_player, int to_move, SearchContext *ctx)
{
    int opponent = root_player == BLACK ? WHITE : BLACK;
    int lead = board->scores[root_player] - board->scores[opponent];
    double value;
    if (terminal_value(board, root_player, 0, &value)) {
        return value;
    }
    value = evaluate_cached(board, root_player, ctx, to_move == root_player);
    value = fmax(-TERMINAL_SCORE / 8, fmin(TERMINAL_SCORE / 8, value));
    return lead == 0 ? value : value + (lead > 0 ? TERMINAL_SCORE / 2 : -TERMINAL_SCORE / 2);
}

/* For a legal push only the first and last opposing cells change. Friendly
 * changes, including broadside moves, are precomputed in the catalog. */
static inline void
apply_catalog_move(
    BoardState *board, const NativeMove *move, int player,
    uint8_t *pushed_cells, int *pushed_count, int *pushoff
)
{
    const MoveEffect *effect = &g_move_catalog[move->id];
    int pushed = 0;
    int ejected = 0;
    int opponent = player == BLACK ? WHITE : BLACK;

    if (board->bits[opponent] & effect->destinations) {
        uint8_t front = effect->front;
        uint8_t end = front;
        do {
            if (pushed_cells != NULL) {
                pushed_cells[pushed] = end;
            }
            ++pushed;
            end = g_neighbors[end][move->dir_idx];
        } while (end != INVALID_INDEX && has_marble(board, opponent, end));
        board->bits[opponent] ^= bit_for(front);
        board->zhash ^= g_zobrist[front][opponent];
        board->feature_totals[opponent] -= g_cell_features[front];
        if (end != INVALID_INDEX) {
            board->bits[opponent] ^= bit_for(end);
            board->zhash ^= g_zobrist[end][opponent];
            board->feature_totals[opponent] += g_cell_features[end];
        } else {
            --board->counts[opponent];
            ejected = 1;
            board->scores[player] += 1;
            board_update_winner(board, player);
        }
    }

    board->bits[player] ^= effect->sources ^ effect->destinations;
    board->zhash ^= effect->hash_delta[player - 1];
    board->feature_totals[player] += effect->feature_delta;

    if (pushed_count != NULL) {
        *pushed_count = pushed;
    }
    if (pushoff != NULL) {
        *pushoff = ejected;
    }

#ifndef NDEBUG
    {
        BoardState rebuilt;
        uint8_t cells[CELL_COUNT];
        board_cells(board, cells);
        assert(board_init(&rebuilt, cells, board->scores[BLACK], board->scores[WHITE]));
        assert(memcmp(board->bits, rebuilt.bits, sizeof(board->bits)) == 0);
        assert(memcmp(board->counts, rebuilt.counts, sizeof(board->counts)) == 0);
        assert(memcmp(board->feature_totals, rebuilt.feature_totals, sizeof(board->feature_totals)) == 0);
        assert(board->winners == rebuilt.winners && board->zhash == rebuilt.zhash);
    }
#endif
}

void
apply_move_native(BoardState *board, const NativeMove *move, int player)
{
    apply_catalog_move(board, move, player, NULL, NULL, NULL);
}

void
apply_move_with_info_native(
    BoardState *board, const NativeMove *move, int player,
    uint8_t *pushed_cells, int *pushed_count, int *pushoff
)
{
    apply_catalog_move(board, move, player, pushed_cells, pushed_count, pushoff);
}

static int
compare_winning_moves(const void *left, const void *right)
{
    const NativeMove *a = (const NativeMove *) left;
    const NativeMove *b = (const NativeMove *) right;
    if (a->count != b->count) {
        return (int) a->count - (int) b->count;
    }
    return compare_ordering_key_tail(a, b);
}

int
find_immediate_terminal_win_native(
    const BoardState *board, int player, int tie_break_lexicographic,
    int root_candidate_limit, SearchResultNative *out_result
)
{
    NativeMove moves[MAX_MOVES];
    NativeMove best_move;
    int opponent = player == BLACK ? WHITE : BLACK;
    int winning_count = 0;
    int legal_count;
    int index;

    if (board->scores[player] < 5 && board->counts[opponent] > 9) {
        return 0;
    }

    legal_count = generate_legal_moves_native(board, player, moves);
    move_clear(&best_move);
    for (index = 0; index < legal_count; ++index) {
        BoardState child = *board;
        apply_move_native(&child, &moves[index], player);
        if (child.scores[player] >= 6 || child.counts[opponent] <= 8) {
            if (prefer_by_tie_break(tie_break_lexicographic, &moves[index], &best_move)) {
                best_move = moves[index];
            }
            moves[winning_count++] = moves[index];
        }
    }
    if (winning_count == 0) {
        return 0;
    }

    out_result->move = best_move;
    out_result->score = TERMINAL_SCORE;
    out_result->nodes = 0;
    out_result->completed_depth = 1;
    out_result->timed_out = 0;
    out_result->avoidance_applied = 0;
    out_result->root_candidate_count = 0;
    if (root_candidate_limit > 0) {
        qsort(moves, (size_t) winning_count, sizeof(moves[0]), compare_winning_moves);
        out_result->root_candidate_count = winning_count < root_candidate_limit ?
            winning_count : root_candidate_limit;
        for (index = 0; index < out_result->root_candidate_count; ++index) {
            out_result->root_candidates[index].move = moves[index];
            out_result->root_candidates[index].score = TERMINAL_SCORE;
            out_result->root_candidates[index].depth = 1;
        }
    }
    return 1;
}

/* Poll the clock in batches inside the tree. Root jobs check immediately. */
static int
search_should_stop(SearchContext *ctx)
{
    return (ctx->deadline_at >= 0.0 || ctx->stop_signal != NULL) &&
        (ctx->deadline_polls++ & 127U) == 0 && deadline_reached(ctx);
}

static void
adjust_history(int16_t *rank, int bonus)
{
    *rank = (int16_t) (*rank + bonus - *rank * abs(bonus) / 1024);
}
/* Extends tactical leaf positions to reduce horizon effects. */
static int
quiescence_native(
    const BoardState *board,
    int to_move,
    int root_player,
    int remaining_depth,
    int remaining_game_moves,
    double alpha,
    double beta,
    SearchContext *ctx,
    uint64_t *nodes,
    double *out_value,
    uint8_t *out_flag
)
{
    double initial_alpha;
    double initial_beta;
    uint64_t key;
    const TTEntry *entry;
    const NativeMove *tt_move;
    const NativeMove *best_move;
    double stand_pat;
    int maximizing;
    double best_value;
    uint8_t flag;
    int tactical_count;
    MoveOrder *order;
    int move_index;
    int opponent;
    /* Later push replies rarely repeat, and would crowd out entries worth keeping. */
    int use_table = remaining_depth >= ctx->quiescence_table_depth;

    if (search_should_stop(ctx)) {
        return 1;
    }
    initial_alpha = alpha;
    initial_beta = beta;
    *nodes += 1;

    key = tt_key_for_state(board, to_move, TT_MODE_QUIESCENCE, remaining_game_moves);
    entry = use_table ? ctx_tt_lookup(ctx, key) : NULL;
    if (entry != NULL && entry->depth >= remaining_depth) {
        if (entry->flag == EXACT) {
            *out_value = entry->value;
            if (out_flag != NULL) {
                *out_flag = EXACT;
            }
            return 0;
        }
        if (entry->flag == LOWERBOUND && entry->value > alpha) {
            alpha = entry->value;
        } else if (entry->flag == UPPERBOUND && entry->value < beta) {
            beta = entry->value;
        }
        if (alpha >= beta) {
            *out_value = entry->value;
            if (out_flag != NULL) {
                *out_flag = entry->flag;
            }
            return 0;
        }
        tt_move = &g_move_catalog[entry->move_id].move;
    } else if (entry != NULL && ctx->fast_pruning) {
        tt_move = &g_move_catalog[entry->move_id].move;
    } else {
        tt_move = &g_move_catalog[0].move;
    }

    if (terminal_value(board, root_player, remaining_depth, &stand_pat)) {
        if (!ctx->fast_pruning && !ctx_tt_store(ctx, key, remaining_depth, stand_pat, EXACT, &g_move_catalog[0].move)) {
            return -1;
        }
        *out_value = stand_pat;
        return 0;
    }

    stand_pat = remaining_game_moves == 0 ? limit_value(board, root_player, to_move, ctx)
        : evaluate_cached(board, root_player, ctx, to_move == root_player);
    if (remaining_depth <= 0 || board_terminal(board) || remaining_game_moves == 0) {
        if (!ctx->fast_pruning && !ctx_tt_store(ctx, key, remaining_depth, stand_pat, EXACT, &g_move_catalog[0].move)) {
            return -1;
        }
        *out_value = stand_pat;
        if (out_flag != NULL) {
            *out_flag = EXACT;
        }
        return 0;
    }

    /* A stored bound may have narrowed the window. Like the full search, label the result
     * against the caller's window, or a full-window probe sees a bound and cannot finish. */
    maximizing = to_move == root_player;
    if (maximizing) {
        if (stand_pat >= beta) {
            flag = stand_pat >= initial_beta ? LOWERBOUND : EXACT;
            if (!ctx->fast_pruning && !ctx_tt_store(ctx, key, remaining_depth, stand_pat, flag, &g_move_catalog[0].move)) {
                return -1;
            }
            *out_value = stand_pat;
            if (out_flag != NULL) {
                *out_flag = flag;
            }
            return 0;
        }
        if (stand_pat > alpha) {
            alpha = stand_pat;
        }
        best_value = stand_pat;
    } else {
        if (stand_pat <= alpha) {
            flag = stand_pat <= initial_alpha ? UPPERBOUND : EXACT;
            if (!ctx->fast_pruning && !ctx_tt_store(ctx, key, remaining_depth, stand_pat, flag, &g_move_catalog[0].move)) {
                return -1;
            }
            *out_value = stand_pat;
            if (out_flag != NULL) {
                *out_flag = flag;
            }
            return 0;
        }
        if (stand_pat < beta) {
            beta = stand_pat;
        }
        best_value = stand_pat;
    }

    order = ctx->move_scratch + (remaining_depth - 1);
    tactical_count = generate_push_moves_native(board, to_move, order->keys);
#ifndef NDEBUG
    {
        NativeMove legal[MAX_MOVES];
        int legal_count = generate_legal_moves_native(board, to_move, legal);
        int pushes = 0;
        int index;
        assert(legal_count >= 0);
        for (index = 0; index < legal_count; ++index) {
            const NativeMove *move = &legal[index];
            uint8_t front = g_neighbors[move->leading][move->dir_idx];
            int enemy = to_move == BLACK ? WHITE : BLACK;
            if (move->is_inline && move->count > 1 && has_marble(board, enemy, front)) {
                int match;
                for (match = 0; match < tactical_count && move->id != (order->keys[match] & MOVE_ID_MASK); ++match) {
                }
                assert(match < tactical_count);
                ++pushes;
            }
        }
        assert(pushes == tactical_count);
    }
#endif
    if (tactical_count < 0) {
        return -1;
    }
    if (tactical_count == 0) {
        if (!ctx->fast_pruning && !ctx_tt_store(ctx, key, remaining_depth, stand_pat, EXACT, &g_move_catalog[0].move)) {
            return -1;
        }
        *out_value = stand_pat;
        if (out_flag != NULL) {
            *out_flag = EXACT;
        }
        return 0;
    }

    best_move = &g_move_catalog[0].move;
    push_order_init(order, tactical_count, tt_move->id);
    opponent = to_move == BLACK ? WHITE : BLACK;

    for (move_index = 0; move_index < tactical_count; ++move_index) {
        BoardState child = *board;
        double child_value = 0.0;
        int child_remaining_game_moves = next_remaining_game_moves(remaining_game_moves);
        int status;
        const NativeMove *move;

        if (search_should_stop(ctx)) {
            return 1;
        }
        if (move_index > 0 && beta <= alpha) {
            break;
        }

        move = move_order_next(order);
        apply_move_native(&child, move, to_move);
        if (remaining_depth > ctx->quiescence_table_depth) {
            ctx_tt_prefetch(ctx, &child, opponent, TT_MODE_QUIESCENCE, child_remaining_game_moves);
        }
        status = quiescence_native(
            &child,
            opponent,
            root_player,
            remaining_depth - 1,
            child_remaining_game_moves,
            alpha,
            beta,
            ctx,
            nodes,
            &child_value,
            NULL
        );
        if (status != 0) {
            return status;
        }

        if (maximizing) {
            if (child_value > best_value ||
                    (child_value == best_value &&
                        prefer_by_tie_break(ctx->tie_break_lexicographic, move, best_move))) {
                best_value = child_value;
                best_move = move;
            }
            if (best_value > alpha) {
                alpha = best_value;
            }
            if (beta <= alpha) {
                break;
            }
        } else {
            if (child_value < best_value ||
                    (child_value == best_value &&
                        prefer_by_tie_break(ctx->tie_break_lexicographic, move, best_move))) {
                best_value = child_value;
                best_move = move;
            }
            if (best_value < beta) {
                beta = best_value;
            }
            if (beta <= alpha) {
                break;
            }
        }
    }

    flag = EXACT;
    if (best_value <= initial_alpha) {
        flag = UPPERBOUND;
    } else if (best_value >= initial_beta) {
        flag = LOWERBOUND;
    }
    if (use_table && !ctx_tt_store(ctx, key, remaining_depth, best_value, flag, best_move)) {
        return -1;
    }

    *out_value = best_value;
    if (out_flag != NULL) {
        *out_flag = flag;
    }
    return 0;
}

#define SETTLED 2       /* another thread finished the node at ctx->settled_ply */
#define DEPTH_SETTLED 3 /* another thread finished the whole iteration */
#define SETTLED_POLL 256U

/* Threads split the tree, so one can still be working below a node that another has finished.
 * Look from the root down for the first such node: its result makes everything below it moot. */
static int
find_settled_node(SearchContext *ctx, int ply)
{
    int above;
    const LazyShare *team = TEAM(ctx);
    if (team->best_depth >= ctx->root_depth) {
        return DEPTH_SETTLED;
    }
    for (above = 1; above <= ply && above < PATH_PLIES; ++above) {
        const PathNode *node = &ctx->path[above];
        const TTEntry *entry = ctx_tt_lookup(ctx, node->key);
        if (entry != NULL && entry->depth >= node->depth && (entry->flag == EXACT ||
                (entry->flag == LOWERBOUND && entry->value >= node->beta) ||
                (entry->flag == UPPERBOUND && entry->value <= node->alpha))) {
            ctx->settled_ply = above;
            ctx->settled_value = entry->value;
            ctx->settled_flag = entry->flag;
            return SETTLED;
        }
    }
    return 0;
}

/* Probcut, in deep timed searches: a search PROBCUT_PLIES shallower that clears the bound by a
 * margin settles the node. The even gap keeps the parity, and depths 4 and 8 already agree
 * within 0.11 marbles (one standard deviation). */
#define PROBCUT_MIN_DEPTH 8
#define PROBCUT_PLIES 6
#define PROBCUT_MARGIN 0.10

/* Recursively searches the game tree with alpha-beta pruning and TT support. */
/* Frontier margins are fractions of the marble weight per ply, so they follow each preset's
 * eval scale. A quiet move rarely swings the positional terms by more than a quarter marble. */
static const int LMP_COUNTS[4] = {0, 12, 20, 32};

static int
lmp_count(const SearchParams *params, int depth)
{
    if (params->lmp_scale <= 0.0) {
        return depth <= 3 ? LMP_COUNTS[depth] : MAX_MOVES + 1;
    }
    return (int) (params->lmp_base + params->lmp_scale * depth * depth);
}

/* Stores and returns a pruned node's bound. A TT bound may have narrowed the window, so the
 * flag is judged against the caller's window, as the stand-pat fix does. */
static int
fail_hard(
    SearchContext *ctx, uint64_t key, int depth, int maximizing,
    double alpha, double beta, double initial_alpha, double initial_beta,
    double *out_value, uint8_t *out_flag
)
{
    double bound = maximizing ? beta : alpha;
    uint8_t flag = maximizing ? (bound >= initial_beta ? LOWERBOUND : EXACT)
                              : (bound <= initial_alpha ? UPPERBOUND : EXACT);
    if (!ctx_tt_store(ctx, key, depth, bound, flag, &g_move_catalog[0].move)) {
        return -1;
    }
    *out_value = bound;
    if (out_flag != NULL) {
        *out_flag = flag;
    }
    return 0;
}

static int
minimax_native(
    const BoardState *board,
    int to_move,
    int root_player,
    int depth,
    int remaining_game_moves,
    int max_quiescence_depth,
    double alpha,
    double beta,
    SearchContext *ctx,
    uint64_t *nodes,
    double *out_value,
    uint8_t *out_flag
)
{
    double initial_alpha;
    double initial_beta;
    uint64_t key;
    const TTEntry *entry;
    const NativeMove *tt_move;
    const NativeMove *best_move;
    int legal_count;
    const NativeMove *killer;
    const NativeMove *preferred;
    MoveOrder *order;
    uint16_t searched[MAX_MOVES];
    int searched_count = 0;
    int reduction;
    int move_index;
    int maximizing;
    int opponent;
    double best_value;
    uint8_t flag;
    int frontier;
    int pushes;
    int quiet;
    double static_eval = NAN;
    double futility_value = NAN;
    int lmp_limit = MAX_MOVES + 1;
    int ply = ctx->next_ply;
    int status;
    int claims = TEAM(ctx) != NULL && depth >= CLAIM_MIN_DEPTH;
    uint16_t deferred[MAX_MOVES];
    uint8_t deferred_rank[MAX_MOVES];
    int deferred_count = 0;
    int after_null = ctx->null_active;

    /* Deep searches only forbid two passes in a row; others allow one pass per line. */
    if (ctx->features & SEARCH_DEEP_TIMED) {
        ctx->null_active = 0;
    }
    if (search_should_stop(ctx)) {
        return 1;
    }
    initial_alpha = alpha;
    initial_beta = beta;
    if (remaining_game_moves == 0) {
        *out_value = limit_value(board, root_player, to_move, ctx);
        if (out_flag != NULL) {
            *out_flag = EXACT;
        }
        return 0;
    }
    if (depth == 0 && !is_terminal_position(board) && max_quiescence_depth > 0) {
        return quiescence_native(
            board,
            to_move,
            root_player,
            max_quiescence_depth,
            remaining_game_moves,
            alpha,
            beta,
            ctx,
            nodes,
            out_value,
            out_flag
        );
    }
    *nodes += 1;

    key = tt_key_for_state(board, to_move, TT_MODE_FULL, remaining_game_moves);
    entry = ctx_tt_lookup(ctx, key);
    if (entry != NULL && entry->depth >= depth) {
        if (entry->flag == EXACT) {
            *out_value = entry->value;
            if (out_flag != NULL) {
                *out_flag = EXACT;
            }
            return 0;
        }
        if (entry->flag == LOWERBOUND && entry->value > alpha) {
            alpha = entry->value;
        } else if (entry->flag == UPPERBOUND && entry->value < beta) {
            beta = entry->value;
        }
        if (alpha >= beta) {
            *out_value = entry->value;
            if (out_flag != NULL) {
                *out_flag = entry->flag;
            }
            return 0;
        }
        tt_move = &g_move_catalog[entry->move_id].move;
    } else if (entry != NULL && ctx->fast_pruning) {
        tt_move = &g_move_catalog[entry->move_id].move;
    } else {
        tt_move = &g_move_catalog[0].move;
    }

    if (terminal_value(board, root_player, depth, out_value)) {
        return 0;
    }

    if (depth == 0) {
        *out_value = evaluate_cached(board, root_player, ctx, to_move == root_player);
        if (out_flag != NULL) {
            *out_flag = EXACT;
        }
        return 0;
    }

    maximizing = to_move == root_player;
    opponent = to_move == BLACK ? WHITE : BLACK;

    /* Without a table move the ordering is a guess; a shallower pass costs less and seeds one. */
    if (ctx->fast_pruning && ctx->params.iir_depth > 0 && depth >= ctx->params.iir_depth &&
            !move_has_value(tt_move)) {
        --depth;
    }
    if (claims && ply < PATH_PLIES) {
        ctx->path[ply] = (PathNode) {key, initial_alpha, initial_beta, depth};
    }

    /* Shallow nodes away from the move limit may trust the static eval with a margin. */
    frontier = ctx->fast_pruning && (remaining_game_moves < 0 || remaining_game_moves > depth);
    if (frontier && depth <= ctx->params.rfp_depth && (ctx->features & SEARCH_RFP) &&
            (maximizing ? isfinite(beta) : isfinite(alpha))) {
        double margin = ctx->params.rfp_margin * fabs(ctx->weights[0]) * depth;
        static_eval = evaluate_cached(board, root_player, ctx, to_move == root_player);
        if (maximizing ? static_eval - margin >= beta : static_eval + margin <= alpha) {
            return fail_hard(ctx, key, depth, maximizing, alpha, beta, initial_alpha, initial_beta,
                             out_value, out_flag);
        }
    }
    if (frontier && depth <= ctx->params.futility_depth && (ctx->features & SEARCH_FUTILITY)) {
        double margin = ctx->params.futility_margin * fabs(ctx->weights[0]) * depth;
        if (isnan(static_eval)) {
            static_eval = evaluate_cached(board, root_player, ctx, to_move == root_player);
        }
        futility_value = maximizing ? static_eval + margin : static_eval - margin;
    }
    if (frontier && depth <= ctx->params.lmp_depth && (ctx->features & SEARCH_LMP)) {
        lmp_limit = lmp_count(&ctx->params, depth);
    }

    /* Null move: if passing still clears the bound, a real move will too. Skipped inside
     * another null search and near the move limit, where a pass changes the outcome. */
    if ((ctx->features & SEARCH_NULL_MOVE) && ctx->fast_pruning && !after_null && depth >= 3 &&
            (remaining_game_moves < 0 || remaining_game_moves > depth) &&
            (maximizing ? isfinite(beta) : isfinite(alpha))) {
        if (isnan(static_eval)) {
            static_eval = evaluate_cached(board, root_player, ctx, to_move == root_player);
        }
        if (maximizing ? static_eval >= beta : static_eval <= alpha) {
            int null_depth = depth - 1 - (ctx->params.null_divisor > 0 ?
                ctx->params.null_base + depth / ctx->params.null_divisor : (depth >= 6 ? 3 : 2));
            double null_value = 0.0;
            ctx->null_active = 1;
            ctx->next_ply = ply + 1;
            status = minimax_native(board, opponent, root_player, null_depth > 0 ? null_depth : 0,
                next_remaining_game_moves(remaining_game_moves), max_quiescence_depth,
                maximizing ? nextafter(beta, -INFINITY) : alpha,
                maximizing ? beta : nextafter(alpha, INFINITY),
                ctx, nodes, &null_value, NULL);
            ctx->null_active = 0;
            if (status != 0) {
                goto unwind;
            }
            if (maximizing ? null_value >= beta : null_value <= alpha) {
                /* Fail hard: a won line found after a pass proves nothing about mate distance. */
                return fail_hard(ctx, key, depth, maximizing, alpha, beta, initial_alpha, initial_beta,
                                 out_value, out_flag);
            }
        }
    }

    if ((ctx->features & SEARCH_DEEP_TIMED) && !ctx->probcut_active && depth >= PROBCUT_MIN_DEPTH &&
            (remaining_game_moves < 0 || remaining_game_moves > depth) &&
            isfinite(alpha) && isfinite(beta) && nextafter(alpha, INFINITY) >= beta) {
        double margin = PROBCUT_MARGIN * fabs(ctx->weights[0]);
        double value = 0.0;
        double low;
        double high;
        int above;
        if (isnan(static_eval)) {
            static_eval = evaluate_cached(board, root_player, ctx, to_move == root_player);
        }
        /* Test the side of the window the static eval points to. */
        above = static_eval >= beta;
        low = above ? nextafter(beta + margin, -INFINITY) : alpha - margin;
        high = above ? beta + margin : nextafter(alpha - margin, INFINITY);
        ctx->probcut_active = 1;
        ctx->null_active = after_null;
        ctx->next_ply = ply;
        status = minimax_native(board, to_move, root_player, depth - PROBCUT_PLIES, remaining_game_moves,
            max_quiescence_depth, low, high, ctx, nodes, &value, NULL);
        ctx->probcut_active = 0;
        ctx->null_active = 0;
        if (status != 0) {
            goto unwind;
        }
        if (above ? value >= high : value <= low) {
            return fail_hard(ctx, key, depth, above, alpha, beta, initial_alpha, initial_beta,
                             out_value, out_flag);
        }
        if (claims && ply < PATH_PLIES) {
            ctx->path[ply] = (PathNode) {key, initial_alpha, initial_beta, depth};
        }
        if (!move_has_value(tt_move)) {
            entry = ctx_tt_lookup(ctx, key);
            if (entry != NULL) {
                tt_move = &g_move_catalog[entry->move_id].move;
            }
        }
    }

    /* Tactical plies occupy the first slices. Each active full ply has its own slice. */
    order = ctx->move_scratch +
        ((size_t) (max_quiescence_depth > 0 ? max_quiescence_depth : 0) + (size_t) (depth - 1));
    best_move = &g_move_catalog[0].move;
    best_value = maximizing ? -INFINITY : INFINITY;
    killer = depth < (int) (sizeof(ctx->killer_moves) / sizeof(ctx->killer_moves[0])) ?
        &ctx->killer_moves[depth] : NULL;
    preferred = NULL;
    if (ctx->fast_pruning) {
        if (is_catalog_move_legal(board, to_move, tt_move)) {
            preferred = tt_move;
        } else if (killer != NULL && is_catalog_move_legal(board, to_move, killer)) {
            preferred = &g_move_catalog[killer->id].move;
        }
    }

    /* Search a validated hint before paying for full generation and ranking. */
    legal_count = 1;
    for (move_index = preferred != NULL ? -1 : 0; move_index < legal_count + deferred_count; ++move_index) {
        const NativeMove *move;
        int rank;
        uint64_t claim = 0;
        BoardState child = *board;
        double child_value;
        int child_remaining_game_moves = next_remaining_game_moves(remaining_game_moves);
        double probe_alpha;
        double probe_beta;

        if (search_should_stop(ctx)) {
            return 1;
        }
        if (claims && ctx->settled_polls++ % SETTLED_POLL == 0 && (status = find_settled_node(ctx, ply)) != 0) {
            goto unwind;
        }
        if (searched_count > 0 && beta <= alpha) {
            break;
        }
        if (move_index == 0) {
            legal_count = generate_search_moves_native(board, to_move, order->keys);
            if (legal_count < 0) {
                return -1;
            }
            if (legal_count == 0) {
                *out_value = evaluate_cached(board, root_player, ctx, to_move == root_player);
                if (out_flag != NULL) {
                    *out_flag = EXACT;
                }
                return 0;
            }
            move_order_init(order, board, to_move, legal_count, tt_move,
                            killer != NULL ? killer : tt_move, ctx->fast_pruning ? ctx->history[to_move] : NULL);
        }
        if (move_index > 0 && move_index >= legal_count) {
            /* Moves other threads were busy with. They are usually in the table by now. */
            move = &g_move_catalog[deferred[move_index - legal_count]].move;
            rank = deferred_rank[move_index - legal_count];
        } else {
            move = move_index < 0 ? preferred : move_order_next(order);
            if (move_index >= 0 && preferred != NULL && move->id == preferred->id) {
                continue;
            }
            rank = searched_count + deferred_count;
        }
        pushes = (g_move_catalog[move->id].destinations & board->bits[opponent]) != 0;
        quiet = !pushes && move_index >= 0 && move_index < legal_count && (killer == NULL || move->id != killer->id);
        if (quiet && searched_count > 0) {
            /* ranked_key places every push and both priority moves before this
             * quiet tail. Neither cutoff condition changes when we skip a move. */
            if (!isnan(futility_value) && (maximizing ? futility_value <= alpha : futility_value >= beta)) {
                if (maximizing ? futility_value > best_value : futility_value < best_value) {
                    best_value = futility_value;
                }
                move_index = legal_count - 1;
                continue;
            }
            if (rank >= lmp_limit) {
                move_index = legal_count - 1;
                continue;
            }
        }

        apply_move_native(&child, move, to_move);
        if (claims && searched_count > 0) {
            claim = claim_tag(child.zhash, depth);
            if (g_claims[claim >> 48] != claim) {
                g_claims[claim >> 48] = claim;
            } else if (move_index < legal_count) {
                deferred[deferred_count] = move->id;
                deferred_rank[deferred_count++] = (uint8_t) (rank < 255 ? rank : 255);
                continue;
            } else {
                claim = 0;
            }
        }
        ctx->next_ply = ply + 1;
        ctx_tt_prefetch(ctx, &child, opponent, depth == 1 ? TT_MODE_QUIESCENCE : TT_MODE_FULL,
                        child_remaining_game_moves);
        probe_alpha = alpha;
        probe_beta = beta;
        if (ctx->fast_pruning && depth >= 2 && searched_count > 0) {
            if (maximizing && isfinite(alpha)) {
                double narrow_beta = nextafter(alpha, INFINITY);
                if (narrow_beta < beta) {
                    probe_beta = narrow_beta;
                }
            } else if (!maximizing && isfinite(beta)) {
                double narrow_alpha = nextafter(beta, -INFINITY);
                if (narrow_alpha > alpha) {
                    probe_alpha = narrow_alpha;
                }
            }
        }
        reduction = 0;
        if ((ctx->features & SEARCH_LMR) && ctx->fast_pruning && depth >= 3 &&
                rank >= ctx->params.lmr_min_moves &&
                (!(ctx->features & SEARCH_DEEP_TIMED) || depth > 6 || rank >= 3) &&
                !is_terminal_position(&child)) {
            /* An ejection always gets full depth. A later non-ejecting push
             * may take a smaller reduction, with the same full-depth retry. */
            int reduce_push = (ctx->features & SEARCH_DEEP_TIMED) && depth >= 4 &&
                rank >= 3 && child.scores[to_move] == board->scores[to_move];
            if ((!pushes || reduce_push) && (killer == NULL || move->id != killer->id)) {
                if (ctx->features & SEARCH_LMR_LOG) {
                    reduction = ctx->reductions[depth < LMR_DEPTHS ? depth : LMR_DEPTHS - 1]
                                               [rank < LMR_MOVES ? rank : LMR_MOVES - 1];
                    if (ctx->params.lmr_null_window > 0 && nextafter(alpha, INFINITY) >= beta) {
                        /* Retain the original short-range tactical coverage. */
                        reduction += ((ctx->features & SEARCH_DEEP_TIMED) && depth <= 6)
                            ? 1 : ctx->params.lmr_null_window;
                    }
                    if (pushes) {
                        reduction /= 2;
                    } else if ((ctx->features & SEARCH_DEEP_TIMED) &&
                            ctx->history[to_move][move->id] > 128) {
                        --reduction;
                    }
                    if (reduction < 1) {
                        reduction = 1;
                    } else if (reduction > depth - 2) {
                        reduction = depth - 2;
                    }
                } else {
                    reduction = rank >= 8 && depth >= 4 ? 2 : 1;
                }
            }
        }
        status = 0;
        if (reduction > 0) {
            /* A reduced probe that improves the bound must be repeated at full depth. */
            status = minimax_native(&child, opponent, root_player, depth - 1 - reduction,
                child_remaining_game_moves, max_quiescence_depth, probe_alpha, probe_beta, ctx, nodes,
                &child_value, NULL);
            ctx->next_ply = ply + 1;
            if (status == 0 && (maximizing ? child_value > alpha : child_value < beta)) {
                reduction = 0;
            }
        }
        if (status == 0 && reduction > 0) {
            /* The reduced probe stands. */
        } else if (status != 0) {
            release_claim(claim);
            goto unwind;
        } else if (ctx->fast_pruning && depth == 1 && child_remaining_game_moves != 0 &&
                max_quiescence_depth > 0 && !is_terminal_position(&child)) {
            status = quiescence_native(&child, opponent, root_player, max_quiescence_depth,
                child_remaining_game_moves, alpha, beta, ctx, nodes,
                &child_value, NULL);
        } else {
            status = minimax_native(&child, opponent, root_player, depth - 1, child_remaining_game_moves,
                max_quiescence_depth, probe_alpha, probe_beta, ctx, nodes,
                &child_value, NULL);
        }
        if (status == 0 && (probe_alpha != alpha || probe_beta != beta) && child_value > alpha && child_value < beta) {
            ctx->next_ply = ply + 1;
            status = minimax_native(&child, opponent, root_player, depth - 1, child_remaining_game_moves,
                max_quiescence_depth, alpha, beta, ctx, nodes,
                &child_value, NULL);
        }
        release_claim(claim);
        if (status != 0) {
            goto unwind;
        }

        if ((maximizing ? child_value > best_value : child_value < best_value) ||
                (child_value == best_value &&
                    prefer_by_tie_break(ctx->tie_break_lexicographic, move, best_move))) {
            best_value = child_value;
            best_move = move;
        }
        if (maximizing && best_value > alpha) {
            alpha = best_value;
        } else if (!maximizing && best_value < beta) {
            beta = best_value;
        }
        if (beta <= alpha) {
            if (killer != NULL) {
                ctx->killer_moves[depth] = *move;
            }
            if (ctx->fast_pruning) {
                int bonus = depth > 8 ? 512 : 8 * depth * depth;
                int16_t *history = ctx->history[to_move];
                int prior;
                adjust_history(&history[move->id], bonus);
                for (prior = 0; prior < searched_count; ++prior) {
                    adjust_history(&history[searched[prior]], -bonus);
                }
            }
            break;
        }
        searched[searched_count++] = move->id;
    }

    flag = EXACT;
    if (best_value <= initial_alpha) {
        flag = UPPERBOUND;
    } else if (best_value >= initial_beta) {
        flag = LOWERBOUND;
    }
    if (!ctx_tt_store(ctx, key, depth, best_value, flag, best_move)) {
        return -1;
    }

    *out_value = best_value;
    if (out_flag != NULL) {
        *out_flag = flag;
    }
    return 0;

unwind:
    if (status == SETTLED && ctx->settled_ply == ply) {
        *out_value = ctx->settled_value;
        if (out_flag != NULL) {
            *out_flag = ctx->settled_flag;
        }
        return 0;
    }
    return status;
}

/* Initializes per-search context state from immutable search inputs. */
static int
init_search_context(
    SearchContext *ctx,
    const double *weights,
    int tie_break_lexicographic,
    double deadline_at,
    int requested_depth,
    int max_quiescence_depth
)
{
    size_t plies = (size_t) (requested_depth > 1 ? requested_depth - 1 : 0) +
        (size_t) (max_quiescence_depth > 0 ? max_quiescence_depth : 0);

    memset(ctx, 0, sizeof(*ctx));
    memcpy(ctx->weights, weights, sizeof(double) * FEATURE_COUNT);
    ctx->features = g_search_features;
    if (!nnue_matches(weights)) {
        ctx->features &= ~SEARCH_NNUE;
    }
    if (deadline_at < 0.0 || requested_depth < DEEP_TIMED_MIN_DEPTH) {
        ctx->features &= ~SEARCH_DEEP_TIMED;
    }
    if (ctx->features & SEARCH_DEEP_TIMED) {
        ctx->params = g_deep_params;
        ctx->reductions = g_deep_lmr_reductions;
        ctx->quiescence_table_depth = max_quiescence_depth;
        if (ctx->features & SEARCH_NNUE) {
            ctx->score_step = fabs(weights[0]) / DEEP_SCORE_STEPS;
        }
    } else {
        ctx->params = g_search_params;
        ctx->reductions = g_lmr_reductions;
    }
    ctx->tie_break_lexicographic = tie_break_lexicographic;
    ctx->deadline_at = deadline_at;
    if (plies > SIZE_MAX / sizeof(MoveOrder)) {
        return 0;
    }
    if (plies > 0) {
        ctx->move_scratch = (MoveOrder *) malloc(plies * sizeof(MoveOrder));
        if (ctx->move_scratch == NULL) {
            return 0;
        }
    }
    return 1;
}

/* Releases data private to this coordinator or worker. */
static void
free_search_context(SearchContext *ctx)
{
    tt_free(&ctx->tt);
    free(ctx->eval_cache);
    ctx->eval_cache = NULL;
    free(ctx->move_scratch);
    ctx->move_scratch = NULL;
}

/* Evaluates one ordered root move using the existing recursive search logic. */
static int
evaluate_root_move(
    const BoardState *board,
    const NativeMove *move,
    int player,
    int opponent,
    int depth_after_move,
    int max_quiescence_depth,
    int root_remaining_game_moves,
    double alpha,
    double beta,
    SearchContext *ctx,
    uint64_t *nodes,
    double *out_value,
    uint8_t *out_flag
)
{
    BoardState child = *board;
    uint8_t result_flag = EXACT;
    int child_remaining_game_moves = next_remaining_game_moves(root_remaining_game_moves);
    int status;

    if (deadline_reached(ctx)) {
        return 1;
    }

    apply_move_native(&child, move, player);
    *nodes += 1;
    ctx->next_ply = 1;
    status = minimax_native(
        &child,
        opponent,
        player,
        depth_after_move,
        child_remaining_game_moves,
        max_quiescence_depth,
        alpha,
        beta,
        ctx,
        nodes,
        out_value,
        &result_flag
    );
    if (status == 0 && out_flag != NULL) {
        *out_flag = result_flag;
    }
    return status;
}

/* Evaluates an indexed root move using the current search window. */
static int
evaluate_ordered_root_move(
    const RootSearch *root, int job, int depth,
    double alpha, double beta, SearchContext *ctx,
    uint64_t *nodes, double *value, uint8_t *flag
)
{
    return evaluate_root_move(root->board, &root->ordered_root[job], root->player,
        root->opponent, depth - 1, root->max_quiescence_depth,
        root->root_remaining_game_moves, alpha, beta, ctx, nodes, value, flag);
}

static int
root_wins_tie(const RootSearch *root, int candidate, int incumbent)
{
    if (incumbent < 0) {
        return 1;
    }
    if (!root->tie_break_lexicographic) {
        return candidate < incumbent;
    }
    return prefer_by_tie_break(1, &root->ordered_root[candidate], &root->ordered_root[incumbent]);
}

static double
root_cutoff(const RootSearch *root, int candidate, int incumbent, double score)
{
    return root_wins_tie(root, candidate, incumbent) ? nextafter(score, -INFINITY) : score;
}

#ifndef ABALONE_SINGLE_THREADED
/* Root splitting isolates every root job, so deeper frontier pruning stops paying for itself:
 * with it, depth 11 on four workers searched 25% more nodes at equal strength. Root-split
 * contexts keep the original frontier limits; Lazy SMP and single-threaded search use the
 * deeper ones. */
static void
use_root_split_frontier(SearchParams *params)
{
    if (params->rfp_depth > 3) {
        params->rfp_depth = 3;
    }
    if (params->futility_depth > 2) {
        params->futility_depth = 2;
    }
    if (params->lmp_depth > 3) {
        params->lmp_depth = 3;
    }
    params->lmp_scale = 0.0;
}

/* Workers split a fixed TT budget, four full tables, so memory stays flat as workers grow. */
static size_t
worker_tt_limit(int worker_count)
{
    size_t budget = (size_t) ABALONE_TT_MAX_ENTRIES * 4U;
    size_t limit = ABALONE_TT_MAX_ENTRIES;
    while (limit > 65536U && limit * (size_t) worker_count > budget) {
        limit >>= 1;
    }
    return limit;
}

/* Selective search makes a move's value depend on its window, table, history and killers.
 * Untimed searches must repeat exactly, so with isolate set each job resets that state to the
 * generation's seed and every probe uses the incumbent fixed when the generation began. */
static void
drain_root_jobs(RootSearchThreadPool *pool, SearchContext *ctx, int isolate)
{
    for (;;) {
        int job;
        int status;
        uint8_t flag = EXACT;
        uint64_t nodes = 0;
        double value = 0.0;
        double cutoff;

        root_mutex_lock(&pool->mutex);
        if (pool->status != 0 || pool->next_job_index >= pool->end_job_index) {
            root_mutex_unlock(&pool->mutex);
            break;
        }
        job = pool->next_job_index++;
        root_mutex_unlock(&pool->mutex);

        if (isolate) {
            tt_free(&ctx->tt);
            if (!tt_init_limited(&ctx->tt, 1024U, worker_tt_limit(pool->worker_count))) {
                root_mutex_lock(&pool->mutex);
                pool->status = -1;
                root_mutex_unlock(&pool->mutex);
                break;
            }
            memcpy(ctx->history, pool->history_seed, sizeof(ctx->history));
            memset(ctx->killer_moves, 0, sizeof(ctx->killer_moves));
        }
        cutoff = root_cutoff(&pool->root, job, pool->start_index, pool->start_score);
        status = evaluate_ordered_root_move(&pool->root, job, pool->depth, cutoff, nextafter(cutoff, INFINITY),
            ctx, &nodes, &value, &flag);
        if (status == 0 && flag == LOWERBOUND) {
            status = evaluate_ordered_root_move(&pool->root, job, pool->depth, cutoff, INFINITY,
                ctx, &nodes, &value, &flag);
        }

        root_mutex_lock(&pool->mutex);
        pool->nodes += nodes;
        if (status != 0) {
            if (pool->status == 0 || status < 0) {
                pool->status = status;
            }
        } else if (flag == LOWERBOUND) {
            pool->status = -1;
        } else {
            if (flag == EXACT && (value > pool->best_score ||
                    (value == pool->best_score && root_wins_tie(&pool->root, job, pool->best_index)))) {
                pool->best_score = value;
                pool->best_index = job;
            }
            if (--pool->jobs_remaining == 0 && pool->best_index >= 0) {
                set_search_signal(&pool->proof_complete, 1);
            }
        }
        root_mutex_unlock(&pool->mutex);
    }
}

static int prove_root_depth(
    const RootSearch *root, int depth, int legal_count,
    double guess, double spread, SearchContext *ctx,
    uint64_t *nodes, int *best_index, double *score
);

static double
aspiration_spread(const double *weights)
{
    return fabs(weights[1]) + fabs(weights[2]) + fabs(weights[4]) + 1.0;
}

static void
share_finished_depth(LazyShare *share, int depth, double score, uint16_t move_id)
{
    root_mutex_lock(share->mutex);
    if (depth > share->score_depth[depth & 1]) {
        share->score_depth[depth & 1] = depth;
        share->scores[depth & 1] = score;
    }
    if (depth > share->best_depth) {
        share->best_depth = depth;
        share->best_move_id = move_id;
        share->best_score = score;
        if (depth >= share->main_depth) {
            set_search_signal(&share->jump, 1);
        }
    }
    root_mutex_unlock(share->mutex);
}

/* Helpers search the whole root and share the table with the main thread. In deep timed searches
 * all threads work on the same depth and split its moves between them; otherwise they spread
 * over different depths. Either way they can hand a finished depth to the main thread. */
static void
lazy_helper_search(RootSearchThreadPool *pool, int helper_index, SearchContext *ctx)
{
    RootSearch root = pool->root;
    NativeMove *ordered = (NativeMove *) malloc(sizeof(NativeMove) * MAX_MOVES);
    double parity_scores[2] = {NAN, NAN};
    double spread = aspiration_spread(pool->weights);
    uint64_t nodes = 0;
    int depth;

    if (ordered == NULL) {
        return;
    }
    root.ordered_root = ordered;
    for (depth = pool->lazy_share_on ? 1 : 1 + (helper_index & 1); depth <= pool->requested_depth;
            depth = next_depth(ctx, depth, pool->requested_depth)) {
        const TTEntry *entry;
        NativeMove hint;
        int best_index = -1;
        double score = 0.0;
        int status;

        if (search_signal_set(&pool->lazy_stop)) {
            break;
        }
        if (pool->lazy_share_on) {
            /* Stockfish's old skip pattern: helper k sits out alternating runs of depths, so
             * the threads spread over several depths instead of crowding the same one. */
            static const int SKIP_SIZE[20] = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
            static const int SKIP_PHASE[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};
            int slot = (helper_index + 1) % 20;
            int best_depth;
            root_mutex_lock(&pool->mutex);
            best_depth = pool->lazy_share.best_depth;
            if (ctx->share != NULL && pool->lazy_share.score_depth[depth & 1] > 0) {
                parity_scores[depth & 1] = pool->lazy_share.scores[depth & 1];
            }
            root_mutex_unlock(&pool->mutex);
            if (depth <= best_depth ||
                    (ctx->share == NULL && slot > 0 && ((depth + SKIP_PHASE[slot]) / SKIP_SIZE[slot]) % 2 != 0)) {
                continue;
            }
        }
        entry = ctx_tt_lookup(ctx, root.key);
        hint = entry != NULL ? g_move_catalog[entry->move_id].move : g_move_catalog[0].move;
        memcpy(ordered, pool->lazy_moves, sizeof(NativeMove) * (size_t) pool->lazy_count);
        order_moves(root.board, root.player, ordered, pool->lazy_count, &hint, &g_move_catalog[0].move, NULL);
        status = prove_root_depth(&root, depth, pool->lazy_count, parity_scores[depth & 1], spread,
                                  ctx, &nodes, &best_index, &score);
        if (status == 1) {
            break;
        }
        /* Anything else but success means the depth is settled or lost; go on to the next. */
        if (status == 0) {
            parity_scores[depth & 1] = score;
            ctx_tt_store(ctx, root.key, depth, score, EXACT, &ordered[best_index]);
            if (pool->lazy_share_on) {
                share_finished_depth(&pool->lazy_share, depth, score, ordered[best_index].id);
            }
        }
    }
    free(ordered);
    root_mutex_lock(&pool->mutex);
    pool->nodes += nodes;
    root_mutex_unlock(&pool->mutex);
}

static void
root_search_worker_loop(RootSearchWorker *worker)
{
    RootSearchThreadPool *pool = worker->pool;
    uint64_t seen_generation = 0;
    uint64_t seen_search = 0;
    SearchContext *ctx = &worker->ctx;
    for (;;) {
        int ready = 1;
        root_mutex_lock(&pool->mutex);
        while (!pool->stop && seen_generation == pool->generation) {
            root_condition_wait(&pool->work_available, &pool->mutex);
        }
        if (pool->stop) {
            root_mutex_unlock(&pool->mutex);
            break;
        }
        seen_generation = pool->generation;
        root_mutex_unlock(&pool->mutex);

        if (seen_search != pool->search_id) {
            /* The preceding caller released the caches after all workers finished. */
            ready = init_search_context(ctx, pool->weights, pool->root.tie_break_lexicographic,
                pool->deadline_at, pool->requested_depth, pool->root.max_quiescence_depth);
            ctx->fast_pruning = 1;
            seen_search = pool->search_id;
        }

        tt_free(&ctx->tt);
        ctx->deadline_polls = 0;
        memset(ctx->killer_moves, 0, sizeof(ctx->killer_moves));
        if (pool->lazy_mode) {
            /* A helper that cannot start only costs speed; the main thread still answers. */
            if (ready) {
                ctx->tt_seed = NULL;
                ctx->shared_tt = pool->shared_tt;
                ctx->stop_signal = &pool->lazy_stop;
                ctx->share = pool->lazy_share_on && (ctx->features & SEARCH_DEEP_TIMED) ? &pool->lazy_share : NULL;
                lazy_helper_search(pool, (int) (worker - pool->workers), ctx);
                ctx->shared_tt = NULL;
                ctx->stop_signal = NULL;
                ctx->share = NULL;
            }
        } else if (ready) {
            ctx->tt_seed = pool->tt_seed;
            use_root_split_frontier(&ctx->params);
            drain_root_jobs(pool, ctx, 1);
            ctx->tt_seed = NULL;
        } else {
            root_mutex_lock(&pool->mutex);
            pool->status = -1;
            root_mutex_unlock(&pool->mutex);
        }

        root_mutex_lock(&pool->mutex);
        ++pool->finished_workers;
        root_condition_broadcast(&pool->work_finished);
        root_mutex_unlock(&pool->mutex);
    }
    free_search_context(ctx);
}

/* Publish one immutable set of root jobs after the preceding generation is idle. */
static int
root_search_thread_pool_begin(
    RootSearchThreadPool *pool, int depth, int start_index, int end_index,
    double score, int best_index, const SearchContext *seed, int concurrent_proof
)
{
    /* Normally the coordinator waits until every reader is done. Only a
     * concurrent proof mutates its table while helpers are using the seed. */
    tt_free(&pool->tt_seed_snapshot);
    if (concurrent_proof) {
        if (!tt_clone(&pool->tt_seed_snapshot, &seed->tt)) {
            return 0;
        }
        pool->tt_seed = &pool->tt_seed_snapshot;
    } else {
        pool->tt_seed = &seed->tt;
    }
    memcpy(pool->history_seed, seed->history, sizeof(pool->history_seed));
    pool->start_index = best_index;
    pool->start_score = score;

    root_mutex_lock(&pool->mutex);
    pool->depth = depth;
    pool->best_score = score;
    pool->best_index = best_index;
    pool->next_job_index = start_index;
    pool->end_job_index = end_index;
    pool->jobs_remaining = end_index - start_index;
    pool->status = 0;
    pool->nodes = 0;
    pool->finished_workers = 0;
    set_search_signal(&pool->proof_complete, 0);
    ++pool->generation;
    root_condition_broadcast(&pool->work_available);
    root_mutex_unlock(&pool->mutex);
    return 1;
}

/* A speculative pass can finish without proving its threshold. */
static int
root_search_thread_pool_finish(RootSearchThreadPool *pool, int *best_index, double *score, uint64_t *nodes)
{
    root_mutex_lock(&pool->mutex);
    while (pool->finished_workers < pool->worker_count) {
        root_condition_wait(&pool->work_finished, &pool->mutex);
    }
    pool->tt_seed = NULL;
    root_mutex_unlock(&pool->mutex);

    *best_index = pool->best_index;
    *score = pool->best_score;
    *nodes += pool->nodes;
    if (pool->status != 0) {
        return pool->status;
    }
    return pool->best_index >= 0 ? 0 : 2;
}

#ifdef _WIN32
static unsigned __stdcall
root_search_worker_entry(void *raw_context)
{
    root_search_worker_loop((RootSearchWorker *) raw_context);
    return 0U;
}

static int
start_root_search_worker(RootSearchWorker *worker)
{
    uintptr_t raw_handle = _beginthreadex(NULL, 0, root_search_worker_entry, worker, 0, NULL);
    if (raw_handle == 0U) {
        return 0;
    }
    worker->handle = (HANDLE) raw_handle;
    worker->started = 1;
    return 1;
}

static void
join_root_search_worker(RootSearchWorker *worker)
{
    WaitForSingleObject(worker->handle, INFINITE);
    CloseHandle(worker->handle);
    worker->started = 0;
}
#else
static void *
root_search_worker_entry(void *raw_context)
{
    root_search_worker_loop((RootSearchWorker *) raw_context);
    return NULL;
}

static int
start_root_search_worker(RootSearchWorker *worker)
{
    if (pthread_create(&worker->handle, NULL, root_search_worker_entry, worker) != 0) {
        return 0;
    }
    worker->started = 1;
    return 1;
}

static void
join_root_search_worker(RootSearchWorker *worker)
{
    pthread_join(worker->handle, NULL);
    worker->started = 0;
}
#endif

/* Starts the persistent worker pool used for native root parallelism. */
static int
root_search_thread_pool_init(RootSearchThreadPool *pool, int worker_count)
{
    int worker_index;

    memset(pool, 0, sizeof(*pool));
    pool->worker_count = worker_count;
    if (worker_count <= 0) {
        return 1;
    }

    if (!root_mutex_init(&pool->mutex)) {
        return 0;
    }
    root_condition_init(&pool->work_available);
    root_condition_init(&pool->work_finished);
    pool->sync_ready = 1;

    pool->workers = (RootSearchWorker *) calloc((size_t) worker_count, sizeof(RootSearchWorker));
    if (pool->workers == NULL) {
        root_condition_destroy(&pool->work_available);
        root_condition_destroy(&pool->work_finished);
        root_mutex_destroy(&pool->mutex);
        pool->sync_ready = 0;
        return 0;
    }

    for (worker_index = 0; worker_index < worker_count; ++worker_index) {
        pool->workers[worker_index].pool = pool;
        if (!start_root_search_worker(&pool->workers[worker_index])) {
            root_mutex_lock(&pool->mutex);
            pool->stop = 1;
            root_condition_broadcast(&pool->work_available);
            root_mutex_unlock(&pool->mutex);
            while (--worker_index >= 0) {
                join_root_search_worker(&pool->workers[worker_index]);
            }
            free(pool->workers);
            pool->workers = NULL;
            root_condition_destroy(&pool->work_available);
            root_condition_destroy(&pool->work_finished);
            root_mutex_destroy(&pool->mutex);
            pool->sync_ready = 0;
            return 0;
        }
    }

    return 1;
}

/* Stops the persistent worker pool and releases all synchronization state. */
static void
root_search_thread_pool_destroy(RootSearchThreadPool *pool)
{
    int worker_index;

    if (pool->workers != NULL && pool->sync_ready) {
        root_mutex_lock(&pool->mutex);
        pool->stop = 1;
        root_condition_broadcast(&pool->work_available);
        root_mutex_unlock(&pool->mutex);
    }

    if (pool->workers != NULL) {
        for (worker_index = 0; worker_index < pool->worker_count; ++worker_index) {
            if (pool->workers[worker_index].started) {
                join_root_search_worker(&pool->workers[worker_index]);
            }
        }
        free(pool->workers);
        pool->workers = NULL;
    }

    tt_free(&pool->tt_seed_snapshot);
    if (pool->shared_tt != NULL) {
        shared_tt_free(pool->shared_tt);
        free(pool->shared_tt);
        pool->shared_tt = NULL;
    }

    if (pool->sync_ready) {
        root_condition_destroy(&pool->work_available);
        root_condition_destroy(&pool->work_finished);
        root_mutex_destroy(&pool->mutex);
        pool->sync_ready = 0;
    }
}

static RootSearchThreadPool *
acquire_root_search_pool(RootSearchThreadPool *temporary, int worker_count)
{
    if (exchange_busy(&g_root_pool_busy, 1)) {
        return root_search_thread_pool_init(temporary, worker_count) ? temporary : NULL;
    }
    if (g_root_pool.workers == NULL || g_root_pool.worker_count != worker_count) {
        root_search_thread_pool_destroy(&g_root_pool);
        if (!root_search_thread_pool_init(&g_root_pool, worker_count)) {
            exchange_busy(&g_root_pool_busy, 0);
            return NULL;
        }
    }
    return &g_root_pool;
}

/* Called after every published generation has finished. Idle workers stay parked. */
static void
release_root_search_pool(RootSearchThreadPool *pool)
{
    int index;
    if (pool != &g_root_pool) {
        root_search_thread_pool_destroy(pool);
        return;
    }

    tt_free(&pool->tt_seed_snapshot);
    for (index = 0; index < pool->worker_count; ++index) {
        free_search_context(&pool->workers[index].ctx);
    }
    /* The module's lifetime owns the idle pool. Joining at DLL exit can deadlock. */
    exchange_busy(&g_root_pool_busy, 0);
}
#endif

/* Removes a requested move when the position offers another legal choice. */
static int
exclude_root_move(NativeMove *moves, int *count, const NativeMove *avoid_move)
{
    int index;
    if (*count <= 1 || avoid_move == NULL || !move_has_value(avoid_move)) {
        return 0;
    }
    for (index = 0; index < *count; ++index) {
        if (move_equal(&moves[index], avoid_move)) {
            --*count;
            memmove(&moves[index], &moves[index + 1], sizeof(*moves) * (size_t) (*count - index));
            return 1;
        }
    }
    return 0;
}

/* Preserves the serial reference search and its root candidate diagnostics. */
static int
search_weighted_native_serial(
    const BoardState *board,
    int player,
    const double *weights,
    int requested_depth,
    int max_quiescence_depth,
    int has_deadline,
    int time_budget_ms,
    int has_remaining_game_moves,
    int remaining_game_moves,
    int tie_break_lexicographic,
    const NativeMove *avoid_move,
    int root_candidate_limit,
    SearchResultNative *out_result
)
{
    SearchContext *ctx = (SearchContext *) calloc(1, sizeof(SearchContext));
    NativeMove legal_moves[MAX_MOVES];
    int legal_count;
    int idx;
    int opponent = player == BLACK ? WHITE : BLACK;
    uint64_t total_nodes = 0;
    NativeMove best_move;
    double best_score = 0.0;
    int completed_depth = 0;
    int timed_out = 0;
    int avoidance_applied = 0;
    int root_remaining_game_moves = has_remaining_game_moves ? remaining_game_moves : -1;
    uint64_t root_key;
    RootCandidate *saved_candidates = NULL;
    RootCandidate *depth_candidates = NULL;
    int status = -1;
    int saved_candidate_count = 0;
    int root_candidate_cap = root_candidate_limit;
    double deadline_at = has_deadline ? monotonic_seconds() + (double) time_budget_ms / 1000.0 : -1.0;

    if (root_candidate_cap < 0) {
        root_candidate_cap = 0;
    } else if (root_candidate_cap > MAX_MOVES) {
        root_candidate_cap = MAX_MOVES;
    }

    if (ctx == NULL) {
        return -1;
    }
    if (terminal_value(board, player, requested_depth, &out_result->score)) {
        move_clear(&out_result->move);
        out_result->nodes = 0;
        out_result->completed_depth = 0;
        out_result->timed_out = 0;
        out_result->avoidance_applied = 0;
        out_result->root_candidate_count = 0;
        status = 0;
        goto cleanup;
    }

    legal_count = generate_legal_moves_native(board, player, legal_moves);
    if (legal_count < 0) {
        goto cleanup;
    }
    if (legal_count == 0) {
        move_clear(&out_result->move);
        if (!terminal_value(board, player, requested_depth, &out_result->score)) {
            out_result->score = evaluate_weighted_native(board, player, weights);
        }
        out_result->nodes = 0;
        out_result->completed_depth = 0;
        out_result->timed_out = 0;
        out_result->avoidance_applied = 0;
        out_result->root_candidate_count = 0;
        status = 0;
        goto cleanup;
    }

    if (!init_search_context(ctx, weights, tie_break_lexicographic, deadline_at,
                             requested_depth, max_quiescence_depth) || !tt_init(&ctx->tt, 1024U)) {
        goto cleanup;
    }
    if (root_candidate_cap > 0) {
        saved_candidates = (RootCandidate *) malloc(MAX_MOVES * sizeof(*saved_candidates));
        depth_candidates = (RootCandidate *) malloc(MAX_MOVES * sizeof(*depth_candidates));
        if (saved_candidates == NULL || depth_candidates == NULL) {
            goto cleanup;
        }
    }

    avoidance_applied = exclude_root_move(legal_moves, &legal_count, avoid_move);
    root_key = tt_key_for_root(board, player, root_remaining_game_moves, avoidance_applied);
    best_move = legal_moves[0];

    for (idx = 1; idx <= requested_depth; ++idx) {
        uint64_t iteration_nodes = 0;
        NativeMove current_best_move = best_move;
        double current_best_score = -INFINITY;
        int depth_candidate_count = 0;
        const TTEntry *root_entry;
        NativeMove tt_move;
        NativeMove ordered_root[MAX_MOVES];
        double alpha = -INFINITY;
        double beta = INFINITY;
        int move_index;

        memset(ctx->killer_moves, 0, sizeof(ctx->killer_moves));

        memcpy(ordered_root, legal_moves, sizeof(NativeMove) * legal_count);
        root_entry = tt_lookup(&ctx->tt, root_key);
        if (root_entry != NULL) {
            tt_move = g_move_catalog[root_entry->move_id].move;
        } else {
            move_clear(&tt_move);
        }
        order_moves(board, player, ordered_root, legal_count, &tt_move, idx < (int) (sizeof(ctx->killer_moves) / sizeof(ctx->killer_moves[0])) ? &ctx->killer_moves[idx] : &tt_move, NULL);

        for (move_index = 0; move_index < legal_count; ++move_index) {
            double child_value = 0.0;
            int move_status;

            move_status = evaluate_root_move(
                board,
                &ordered_root[move_index],
                player,
                opponent,
                idx - 1,
                max_quiescence_depth,
                root_remaining_game_moves,
                alpha,
                beta,
                ctx,
                &iteration_nodes,
                &child_value,
                NULL
            );
            if (move_status == 1) {
                timed_out = 1;
                break;
            }
            if (move_status != 0) {
                goto cleanup;
            }

            if (child_value > current_best_score || (child_value == current_best_score && prefer_by_tie_break(ctx->tie_break_lexicographic, &ordered_root[move_index], &current_best_move))) {
                current_best_score = child_value;
                current_best_move = ordered_root[move_index];
            }

            if (root_candidate_cap > 0 && depth_candidate_count < MAX_MOVES) {
                depth_candidates[depth_candidate_count].move = ordered_root[move_index];
                depth_candidates[depth_candidate_count].score = child_value;
                depth_candidates[depth_candidate_count].depth = idx;
                depth_candidate_count += 1;
            }

            if (current_best_score > alpha) {
                alpha = current_best_score;
            }
        }

        total_nodes += iteration_nodes;

        if (timed_out) {
            if (completed_depth == 0 && current_best_score != -INFINITY) {
                best_move = current_best_move;
                best_score = current_best_score;
                saved_candidate_count = depth_candidate_count;
                if (saved_candidate_count > 0) {
                    memcpy(saved_candidates, depth_candidates, sizeof(RootCandidate) * saved_candidate_count);
                }
            }
            break;
        }

        if (!tt_store(&ctx->tt, root_key, idx, current_best_score, EXACT, &current_best_move)) {
            goto cleanup;
        }

        best_move = current_best_move;
        best_score = current_best_score;
        completed_depth = idx;
        saved_candidate_count = depth_candidate_count;
        if (saved_candidate_count > 0) {
            memcpy(saved_candidates, depth_candidates, sizeof(RootCandidate) * depth_candidate_count);
        }
    }

    out_result->move = best_move;
    out_result->score = best_score;
    out_result->nodes = total_nodes;
    out_result->completed_depth = completed_depth;
    out_result->timed_out = timed_out;
    out_result->avoidance_applied = avoidance_applied;
    out_result->root_candidate_count = saved_candidate_count;
    if (saved_candidate_count > 0) {
        memcpy(out_result->root_candidates, saved_candidates, sizeof(RootCandidate) * saved_candidate_count);
    }

    status = 0;
cleanup:
    free(saved_candidates);
    free(depth_candidates);
    free_search_context(ctx);
    free(ctx);
    return status;
}

#define ITERATION_TIME_SLOTS 64

/* Predicts depth d from two-ply growth, t(d) ~ t(d-2) * t(d-1) / t(d-3), since odd and even
 * iterations grow at different rates. Unfinished iterations are discarded, so starting one
 * that cannot finish only burns clock time. Actual times land between 0.25x and 1.9x the
 * estimate, so skip only when even half of it overruns the deadline. */
static int
next_depth_fits(const double *iteration_seconds, int next_depth, double deadline_at)
{
    double last;
    double predicted;
    if (deadline_at < 0.0 || next_depth < 3 || next_depth >= ITERATION_TIME_SLOTS) {
        return 1;
    }
    last = iteration_seconds[next_depth - 1];
    if (last < 0.005) {
        return 1;
    }
    if (next_depth >= 4 && iteration_seconds[next_depth - 3] > 0.0005) {
        predicted = iteration_seconds[next_depth - 2] *
            (last / iteration_seconds[next_depth - 3]);
    } else {
        predicted = 4.0 * last;
    }
    if (predicted < last) {
        predicted = last;
    }
    return monotonic_seconds() + 0.5 * predicted < deadline_at;
}

/* Searches one root move until its score falls inside the window. Most misses are small, so the
 * window follows the last bound and triples in width before that side opens completely: a full
 * window after every near miss used to cost more than half of a deep search. */
static int
measure_root_move(
    const RootSearch *root, int index, int depth, double alpha, double beta,
    double step, double widest, SearchContext *ctx, uint64_t *nodes, double *score
)
{
    for (;;) {
        uint8_t flag = EXACT;
        int status = evaluate_ordered_root_move(root, index, depth, alpha, beta, ctx, nodes, score, &flag);
        if (status != 0 || (flag == EXACT && *score > alpha && *score < beta)) {
            return status;
        }
        if (!isfinite(alpha) && !isfinite(beta)) {
            return flag == EXACT ? 0 : -1;
        }
        step *= 3.0;
        if (step > 9.0 * widest) {
            alpha = -INFINITY;
            beta = INFINITY;
        } else if (*score <= alpha) {
            beta = nextafter(alpha, INFINITY);
            alpha = step > widest ? -INFINITY : *score - step;
        } else {
            alpha = nextafter(beta, -INFINITY);
            beta = step > widest ? INFINITY : *score + step;
        }
    }
}

/* First window as a share of the usual aspiration window, and the widest one before a full search. */
#define DEEP_WINDOW 0.3
#define DEEP_WINDOW_LIMIT 9.0

/* Evaluate the first move in a normal iteration and recover a failed aspiration. */
static int
prove_first_root_move(
    const RootSearch *root, int depth, double guess, double spread,
    SearchContext *ctx, uint64_t *nodes, double *score
)
{
    double alpha = isfinite(guess) ? guess - spread : -INFINITY;
    double beta = isfinite(guess) ? guess + spread : INFINITY;
    uint8_t flag = EXACT;
    int status;
    if ((ctx->features & SEARCH_DEEP_TIMED) && isfinite(guess)) {
        double step = DEEP_WINDOW * spread;
        return measure_root_move(root, 0, depth, guess - step, guess + step, step,
            DEEP_WINDOW_LIMIT * spread, ctx, nodes, score);
    }
    status = evaluate_ordered_root_move(root, 0, depth, alpha, beta, ctx, nodes, score, &flag);
    if (status == 0 && (flag != EXACT || *score <= alpha || *score >= beta) && isfinite(guess)) {
        status = evaluate_ordered_root_move(root, 0, depth, -INFINITY, INFINITY, ctx, nodes, score, &flag);
    }
    return status == 0 && flag != EXACT ? -1 : status;
}

/* Proves a depth on the coordinator using the prior same-parity score as a guess. */
static int
prove_root_depth(
    const RootSearch *root, int depth, int legal_count,
    double guess, double spread, SearchContext *ctx,
    uint64_t *nodes, int *best_index, double *score
)
{
    int deep = (ctx->features & SEARCH_DEEP_TIMED) != 0;
    int claims = TEAM(ctx) != NULL && depth >= 6;
    uint8_t deferred[MAX_MOVES];
    int deferred_count = 0;
    int turn;
    int status;
    ctx->root_depth = depth;
    status = prove_first_root_move(root, depth, guess, spread, ctx, nodes, score);
    if (status != 0) {
        return status;
    }
    *best_index = 0;
    for (turn = 1; turn < legal_count + deferred_count; ++turn) {
        int index = turn < legal_count ? turn : deferred[turn - legal_count];
        uint64_t claim = 0;
        double value;
        uint8_t flag = EXACT;
        double alpha;
        double beta;
        if (claims) {
            claim = claim_tag(root->key ^ mix_hash64(root->ordered_root[index].id + 1ULL), depth);
            if (g_claims[claim >> 48] != claim) {
                g_claims[claim >> 48] = claim;
            } else if (turn < legal_count) {
                deferred[deferred_count++] = (uint8_t) index;
                continue;
            } else {
                claim = 0;
            }
        }
        /* Rounded scores tie often. Only a better one may replace the leader in a deep search. */
        alpha = deep ? *score : root_cutoff(root, index, *best_index, *score);
        /* First test whether a challenger can beat the incumbent. A lower
         * bound from that probe is never published as a completed score. */
        beta = deep ? nextafter(alpha, INFINITY) : INFINITY;
        status = evaluate_ordered_root_move(root, index, depth, alpha, beta, ctx, nodes, &value, &flag);
        if (status == 0 && flag == LOWERBOUND && deep) {
            double step = DEEP_WINDOW * spread;
            status = measure_root_move(root, index, depth, alpha, value + step, step,
                DEEP_WINDOW_LIMIT * spread, ctx, nodes, &value);
            flag = EXACT;
            if (status == 1) {
                /* Out of time while measuring by how much it wins. */
                *best_index = index;
            }
        }
        release_claim(claim);
        if (status != 0 || flag == LOWERBOUND) {
            return status != 0 ? status : -1;
        }
        if (flag == EXACT && (value > *score ||
                (!deep && value == *score && root_wins_tie(root, index, *best_index)))) {
            *score = value;
            *best_index = index;
        }
    }
    return 0;
}

static int
search_weighted_native_single_threaded_fast(
    const RootSearch *root, const double *weights, int requested_depth, double deadline_at,
    const NativeMove *legal_moves, int legal_count, int avoidance_applied,
    SearchResultNative *out_result, struct SharedTT *shared_tt, struct LazyShare *share
)
{
    SearchContext *ctx = (SearchContext *) calloc(1, sizeof(SearchContext));
    NativeMove *ordered_root = root->ordered_root;
    NativeMove best_move = legal_moves[0];
    double best_score = 0.0;
    double parity_scores[2] = {NAN, NAN};
    double spread = fabs(weights[1]) + fabs(weights[2]) + fabs(weights[4]) + 1.0;
    uint64_t total_nodes = 0;
    double iteration_seconds[ITERATION_TIME_SLOTS] = {0.0};
    double share_clock = monotonic_seconds();
    double start = share_clock;
    int owns_solo_tt = 0;
    int completed_depth = 0;
    int depth;
    int following;
    int status = 0;

    if (ctx == NULL) {
        return -1;
    }
    if (!init_search_context(ctx, weights, root->tie_break_lexicographic, deadline_at,
                             requested_depth, root->max_quiescence_depth)) {
        status = -1;
        goto cleanup;
    }
    /* Avoid repeated rehashing in long single-threaded searches, including
     * the browser's fallback and ponder worker. Retain the growing table
     * for fixed-depth work and as a fallback when another search holds the
     * table or its allocation fails. */
    if (shared_tt == NULL && (ctx->features & SEARCH_DEEP_TIMED) && deadline_at > start) {
        owns_solo_tt = !exchange_busy(&g_solo_tt_busy, 1);
        if (owns_solo_tt && shared_tt_begin(&g_solo_tt, SOLO_TT_ENTRIES, root, weights, 1)) {
            shared_tt = &g_solo_tt;
        }
    }
    if (shared_tt == NULL && !tt_init(&ctx->tt, 1024U)) {
        status = -1;
        goto cleanup;
    }
    ctx->fast_pruning = 1;
    ctx->shared_tt = shared_tt;
    if (shared_tt != NULL && shared_tt->history_salt == shared_tt->salt) {
        /* Moves that refuted a lot last turn are still a good first guess. */
        int side;
        int id;
        for (side = 0; side < 3; ++side) {
            for (id = 0; id < MOVE_CATALOG_CAPACITY; ++id) {
                ctx->history[side][id] = (int16_t) (shared_tt->history[side][id] / 2);
            }
        }
    }

#ifndef ABALONE_SINGLE_THREADED
    if (share != NULL) {
        ctx->stop_signal = &share->jump;
        ctx->share = (ctx->features & SEARCH_DEEP_TIMED) ? share : NULL;
    }
#else
    (void) share;
#endif
    for (depth = 1; depth <= requested_depth; depth = following) {
        int best_index = -1;
        double score;
        double iteration_start;
        following = next_depth(ctx, depth, requested_depth);
#ifndef ABALONE_SINGLE_THREADED
        if (share != NULL) {
            int taken = 0;
            root_mutex_lock(share->mutex);
            set_search_signal(&share->jump, 0);
            share->main_depth = depth;
            if (ctx->share != NULL && share->score_depth[depth & 1] > 0) {
                parity_scores[depth & 1] = share->scores[depth & 1];
            }
            if (share->best_depth >= depth) {
                taken = share->best_depth;
                best_move = g_move_catalog[share->best_move_id].move;
                best_score = share->best_score;
            }
            root_mutex_unlock(share->mutex);
            if (taken > 0) {
                /* A helper already proved this depth; take it and move past it. */
                if (taken < ITERATION_TIME_SLOTS && deadline_at >= 0.0) {
                    iteration_seconds[taken] = monotonic_seconds() - share_clock;
                }
                share_clock = monotonic_seconds();
                status = 0;
                completed_depth = taken;
                parity_scores[taken & 1] = best_score;
                following = next_depth(ctx, taken, requested_depth);
                continue;
            }
        }
#endif
        /* Entries from the last turn and overlapping helper iterations can skew
         * the predicted growth by orders of magnitude. Ignore that estimate early
         * in a deep search. The hard deadline still applies within every iteration. */
        if ((!(ctx->features & SEARCH_DEEP_TIMED) ||
                monotonic_seconds() >= start + 0.5 * (deadline_at - start)) &&
                !next_depth_fits(iteration_seconds, depth, deadline_at)) {
            status = 1;
            break;
        }
        iteration_start = deadline_at >= 0.0 ? monotonic_seconds() : 0.0;
        memcpy(ordered_root, legal_moves, sizeof(*legal_moves) * (size_t) legal_count);
        order_moves(root->board, root->player, ordered_root, legal_count,
                    completed_depth > 0 ? &best_move : &g_move_catalog[0].move,
                    &g_move_catalog[0].move, NULL);
        status = prove_root_depth(root, depth, legal_count, parity_scores[depth & 1], spread,
                                  ctx, &total_nodes, &best_index, &score);
#ifndef ABALONE_SINGLE_THREADED
        if (status == DEPTH_SETTLED || (status == 1 && share != NULL &&
                !search_signal_set(&g_cancel_search) &&
                (deadline_at < 0.0 || monotonic_seconds() < deadline_at))) {
            /* Interrupted only because a helper finished this depth: go take its result. */
            ctx->deadline_polls = 0;
            following = depth;
            continue;
        }
#endif
        if (status != 0) {
            /* The first move was the previous choice. Any later leader of this unfinished
             * iteration has already beaten it at the greater depth. */
            if (status == 1 && best_index >= 0 &&
                    (completed_depth == 0 || (best_index > 0 && (ctx->features & SEARCH_DEEP_TIMED)))) {
                best_move = ordered_root[best_index];
                best_score = score;
            }
            break;
        }
        best_move = ordered_root[best_index];
        best_score = score;
        completed_depth = depth;
#ifndef ABALONE_SINGLE_THREADED
        if (ctx->share != NULL) {
            share_finished_depth(share, depth, score, best_move.id);
        }
#endif
#if defined(__EMSCRIPTEN__) && defined(ABALONE_SINGLE_THREADED)
        wasm_publish_iteration(&best_move, best_score, total_nodes, depth);
#endif
        parity_scores[depth & 1] = score;
        if (deadline_at >= 0.0 && depth < ITERATION_TIME_SLOTS) {
            iteration_seconds[depth] = monotonic_seconds() - iteration_start;
        }
        share_clock = monotonic_seconds();
        if (!ctx_tt_store(ctx, root->key, depth, score, EXACT, &best_move)) {
            status = -1;
            goto cleanup;
        }
    }

    out_result->move = best_move;
    out_result->score = best_score;
    out_result->nodes = total_nodes;
    out_result->completed_depth = completed_depth;
    out_result->timed_out = status == 1;
    out_result->avoidance_applied = avoidance_applied;
    out_result->root_candidate_count = 0;
    if (shared_tt != NULL) {
        memcpy(shared_tt->history, ctx->history, sizeof(shared_tt->history));
        shared_tt->history_salt = shared_tt->salt;
    }

cleanup:
    if (owns_solo_tt) {
        exchange_busy(&g_solo_tt_busy, 0);
    }
    free_search_context(ctx);
    free(ctx);
    return status < 0 ? -1 : 0;
}

#ifndef ABALONE_SINGLE_THREADED
static int
search_weighted_native_threaded(
    const RootSearch *root, const double *weights, int requested_depth,
    double start_time, double deadline_at, int worker_count,
    const NativeMove *legal_moves, int legal_count, int avoidance_applied,
    SearchResultNative *out_result
)
{
    SearchContext *ctx;
    RootSearchThreadPool temporary;
    RootSearchThreadPool *pool = acquire_root_search_pool(&temporary, worker_count);
    NativeMove *ordered_root = root->ordered_root;
    NativeMove best_move;
    double best_score = 0.0;
    double parity_scores[2] = {NAN, NAN};
    double earlier_scores[2] = {NAN, NAN};
    int has_deadline = deadline_at >= 0.0;
    double budget = deadline_at - start_time;
    double spread = fabs(weights[1]) + fabs(weights[2]) + fabs(weights[4]) + 1.0;
    uint64_t total_nodes = 0;
    double iteration_seconds[ITERATION_TIME_SLOTS] = {0.0};
    int completed_depth = 0;
    int timed_out = 0;
    int depth;
    int status = 0;
    if (pool == NULL) {
        return search_weighted_native_single_threaded_fast(root, weights, requested_depth,
            deadline_at, legal_moves, legal_count, avoidance_applied, out_result, NULL, NULL);
    }

    ctx = (SearchContext *) calloc(1, sizeof(SearchContext));
    if (ctx == NULL) {
        release_root_search_pool(pool);
        return -1;
    }
    if (!init_search_context(ctx, weights, root->tie_break_lexicographic, deadline_at,
                             requested_depth, root->max_quiescence_depth) || !tt_init(&ctx->tt, 1024U)) {
        status = -1;
        goto cleanup;
    }
    ctx->fast_pruning = 1;
    use_root_split_frontier(&ctx->params);
    pool->root = *root;
    pool->requested_depth = requested_depth;
    pool->deadline_at = deadline_at;
    pool->weights = weights;
    ++pool->search_id;
    best_move = legal_moves[0];

    for (depth = 1; depth <= requested_depth; ++depth) {
        int intermediate_depth = 0;
        int parity;
        int best_index = -1;
        double score;
        double guess;
        int speculative;
        double iteration_start;

        if (!next_depth_fits(iteration_seconds, depth, deadline_at)) {
            timed_out = 1;
            break;
        }
        iteration_start = has_deadline ? monotonic_seconds() : 0.0;
        if (completed_depth >= 8 && requested_depth - completed_depth == 2 &&
                (!has_deadline || monotonic_seconds() - start_time < 0.14 * budget)) {
            intermediate_depth = has_deadline ? depth : 0;
            depth = requested_depth;
        }
        parity = depth & 1;
        guess = parity_scores[parity];
        speculative = depth >= 10 && isfinite(guess) && isfinite(earlier_scores[parity]);
        memcpy(ordered_root, legal_moves, sizeof(*legal_moves) * (size_t) legal_count);
        order_moves(root->board, root->player, ordered_root, legal_count,
                    completed_depth > 0 ? &best_move : &g_move_catalog[0].move,
                    &g_move_catalog[0].move, NULL);

        if (speculative) {
            double step = 1.25 * (guess - earlier_scores[parity]);
            double threshold = guess + fmax(-spread, fmin(spread, step));
            if (!root_search_thread_pool_begin(pool, depth, 0, legal_count, threshold, -1, ctx,
                                               intermediate_depth != 0)) {
                status = -1;
                break;
            }

            if (intermediate_depth != 0) {
                int intermediate_index;
                double intermediate_score;
                ctx->stop_signal = &pool->proof_complete;
                status = prove_root_depth(root, intermediate_depth, legal_count,
                    parity_scores[intermediate_depth & 1], spread, ctx,
                    &total_nodes, &intermediate_index, &intermediate_score);
                ctx->stop_signal = NULL;
                if (status == 0) {
                    best_move = ordered_root[intermediate_index];
                    best_score = intermediate_score;
                    completed_depth = intermediate_depth;
                    ctx->tt_seed = pool->tt_seed;
                    drain_root_jobs(pool, ctx, 0);
                    ctx->tt_seed = NULL;
                }
            }
            {
                int deep_status = root_search_thread_pool_finish(pool, &best_index, &score, &total_nodes);
                status = status < 0 ? status : deep_status;
            }
        } else {
            status = 2;
        }

        if (status == 2) {
            /* An unproved speculative threshold is never a completed result. */
            if (depth == 1) {
                status = prove_root_depth(root, depth, legal_count, guess, spread,
                    ctx, &total_nodes, &best_index, &score);
            } else {
                status = prove_first_root_move(root, depth, guess, spread, ctx, &total_nodes, &score);
                if (status == 0) {
                    if (!root_search_thread_pool_begin(pool, depth, 1, legal_count, score, 0, ctx, 0)) {
                        status = -1;
                    } else {
                        status = root_search_thread_pool_finish(pool, &best_index, &score, &total_nodes);
                    }
                }
            }
        }
        if (status != 0) {
            timed_out = status == 1;
            break;
        }

        best_move = ordered_root[best_index];
        best_score = score;
        completed_depth = depth;
        earlier_scores[parity] = guess;
        parity_scores[parity] = score;
        if (has_deadline && depth < ITERATION_TIME_SLOTS) {
            iteration_seconds[depth] = monotonic_seconds() - iteration_start;
        }
        if (!ctx_tt_store(ctx, root->key, depth, score, EXACT, &best_move)) {
            status = -1;
            break;
        }
    }

    if (status < 0) {
        goto cleanup;
    }
    out_result->move = best_move;
    out_result->score = best_score;
    out_result->nodes = total_nodes;
    out_result->completed_depth = completed_depth;
    out_result->timed_out = timed_out;
    out_result->avoidance_applied = avoidance_applied;
    out_result->root_candidate_count = 0;
cleanup:
    release_root_search_pool(pool);
    free_search_context(ctx);
    free(ctx);
    return status < 0 ? -1 : 0;
}

/* The main thread and helpers search the same root on the shared table.
 * Depth sharing can return a deeper finished iteration from a helper. */
static int
search_weighted_native_lazy(
    const RootSearch *root, const double *weights, int requested_depth, double deadline_at,
    int worker_count, const NativeMove *legal_moves, int legal_count, int avoidance_applied,
    SearchResultNative *out_result
)
{
    RootSearchThreadPool temporary;
    RootSearchThreadPool *pool = acquire_root_search_pool(&temporary, worker_count);
    uint64_t helper_nodes;
    int status;

    if (pool == NULL) {
        return search_weighted_native_single_threaded_fast(root, weights, requested_depth,
            deadline_at, legal_moves, legal_count, avoidance_applied, out_result, NULL, NULL);
    }
    if (pool->shared_tt == NULL) {
        pool->shared_tt = (SharedTT *) calloc(1, sizeof(SharedTT));
    }
    if (pool->shared_tt == NULL || !shared_tt_begin(pool->shared_tt, SHARED_TT_ENTRIES, root, weights,
            (g_search_features & SEARCH_DEEP_TIMED) && deadline_at >= 0.0 && requested_depth >= DEEP_TIMED_MIN_DEPTH)) {
        release_root_search_pool(pool);
        return search_weighted_native_single_threaded_fast(root, weights, requested_depth,
            deadline_at, legal_moves, legal_count, avoidance_applied, out_result, NULL, NULL);
    }

    pool->root = *root;
    pool->requested_depth = requested_depth;
    pool->deadline_at = deadline_at;
    pool->weights = weights;
    pool->lazy_moves = legal_moves;
    pool->lazy_count = legal_count;
    pool->lazy_share_on = (g_search_features & SEARCH_LAZY_SHARE) != 0;
    pool->lazy_share.mutex = &pool->mutex;
    pool->lazy_share.main_depth = 1;
    pool->lazy_share.best_depth = 0;
    pool->lazy_share.score_depth[0] = pool->lazy_share.score_depth[1] = 0;
    set_search_signal(&pool->lazy_share.jump, 0);
    ++pool->search_id;
    root_mutex_lock(&pool->mutex);
    pool->lazy_mode = 1;
    set_search_signal(&pool->lazy_stop, 0);
    pool->status = 0;
    pool->nodes = 0;
    pool->finished_workers = 0;
    ++pool->generation;
    root_condition_broadcast(&pool->work_available);
    root_mutex_unlock(&pool->mutex);

    status = search_weighted_native_single_threaded_fast(root, weights, requested_depth,
        deadline_at, legal_moves, legal_count, avoidance_applied, out_result, pool->shared_tt,
        pool->lazy_share_on ? &pool->lazy_share : NULL);

    set_search_signal(&pool->lazy_stop, 1);
    root_mutex_lock(&pool->mutex);
    while (pool->finished_workers < pool->worker_count) {
        root_condition_wait(&pool->work_finished, &pool->mutex);
    }
    helper_nodes = pool->nodes;
    /* A helper can finish between the coordinator's last check and the stop
     * signal. Count only completed iterations, even at the deadline. */
    if (status == 0 && pool->lazy_share_on &&
            pool->lazy_share.best_depth > out_result->completed_depth) {
        out_result->move = g_move_catalog[pool->lazy_share.best_move_id].move;
        out_result->score = pool->lazy_share.best_score;
        out_result->completed_depth = pool->lazy_share.best_depth;
        out_result->timed_out = out_result->completed_depth < requested_depth;
    }
    pool->lazy_mode = 0;
    root_mutex_unlock(&pool->mutex);
    if (status == 0) {
        out_result->nodes += helper_nodes;
    }
    release_root_search_pool(pool);
    return status;
}
#endif

/* Runs iterative deepening search and returns the best move plus diagnostics. */
int
search_weighted_native(
    const BoardState *board,
    int player,
    const double *weights,
    int requested_depth,
    int max_quiescence_depth,
    int has_deadline,
    int time_budget_ms,
    int has_remaining_game_moves,
    int remaining_game_moves,
    int tie_break_lexicographic,
    const NativeMove *avoid_move,
    int root_candidate_limit,
    SearchResultNative *out_result
)
{
    int remaining = has_remaining_game_moves ? remaining_game_moves : -1;
    double start_time = has_deadline ? monotonic_seconds() : 0.0;
    double deadline_at = has_deadline ? start_time + (double) time_budget_ms / 1000.0 : -1.0;
    NativeMove legal_moves[MAX_MOVES];
    NativeMove ordered_root[MAX_MOVES];
    RootSearch root = {
        board, ordered_root, player, player == BLACK ? WHITE : BLACK,
        max_quiescence_depth, remaining, tie_break_lexicographic, 0
    };
    int legal_count;
    int avoidance_applied;

    if (root_candidate_limit <= 0 && requested_depth > 1 &&
            !is_terminal_position(board) && remaining != 0) {
        /* Reuse transpositions reached at different plies only when even
         * the longest possible tactical continuation is short of the limit. */
        if (has_deadline && requested_depth >= DEEP_TIMED_MIN_DEPTH &&
                (g_search_features & SEARCH_DEEP_TIMED) && remaining > requested_depth &&
                max_quiescence_depth < remaining - requested_depth) {
            root.root_remaining_game_moves = -1;
        }
        legal_count = generate_legal_moves_native(board, player, legal_moves);
        if (legal_count < 0) {
            return -1;
        }
        if (legal_count > 0) {
            avoidance_applied = exclude_root_move(legal_moves, &legal_count, avoid_move);
            root.key = tt_key_for_root(board, player, root.root_remaining_game_moves, avoidance_applied);
#ifndef ABALONE_SINGLE_THREADED
            {
                int worker_count = resolve_root_worker_count_with_cpu_count(legal_count, hardware_thread_count());
                unsigned int features = g_search_features;
                if (worker_count >= 2 && (features & SEARCH_LAZY_SMP) &&
                        (has_deadline || (features & SEARCH_LAZY_ALWAYS))) {
                    return search_weighted_native_lazy(&root, weights, requested_depth, deadline_at,
                        worker_count, legal_moves, legal_count, avoidance_applied, out_result);
                }
                if (worker_count >= 2) {
                    return search_weighted_native_threaded(&root, weights, requested_depth, start_time,
                        deadline_at, worker_count, legal_moves, legal_count, avoidance_applied, out_result);
                }
            }
#endif
            return search_weighted_native_single_threaded_fast(&root, weights, requested_depth,
                deadline_at, legal_moves, legal_count, avoidance_applied, out_result, NULL, NULL);
        }
    }

    return search_weighted_native_serial(board, player, weights, requested_depth, max_quiescence_depth,
        has_deadline, time_budget_ms, has_remaining_game_moves, remaining_game_moves,
        tie_break_lexicographic, avoid_move, root_candidate_limit, out_result);
}

/* Exposes the native serial reference search for parity tests and local benchmarking. */
int
search_weighted_native_serial_for_testing(
    const BoardState *board,
    int player,
    const double *weights,
    int requested_depth,
    int max_quiescence_depth,
    int has_deadline,
    int time_budget_ms,
    int has_remaining_game_moves,
    int remaining_game_moves,
    int tie_break_lexicographic,
    const NativeMove *avoid_move,
    int root_candidate_limit,
    SearchResultNative *out_result
)
{
    return search_weighted_native_serial(
        board,
        player,
        weights,
        requested_depth,
        max_quiescence_depth,
        has_deadline,
        time_budget_ms,
        has_remaining_game_moves,
        remaining_game_moves,
        tie_break_lexicographic,
        avoid_move,
        root_candidate_limit,
        out_result
    );
}
