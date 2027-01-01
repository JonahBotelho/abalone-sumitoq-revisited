const CELL_COUNT = 61;
const FEATURE_COUNT = 9;
const MAX_MOVES = 256;
const MOVE_SIZE = 6;
const SEARCH_RESULT_SIZE = 40;
const ROOT_CANDIDATE_SIZE = 24;

let enginePromise;

async function loadModule(url, threaded) {
    const { default: createModule } = await import(url.href);
    const mod = await createModule();
    mod._wasm_init();
    if (mod._wasm_search_result_size() !== SEARCH_RESULT_SIZE ||
            mod._wasm_root_candidate_size() !== ROOT_CANDIDATE_SIZE) {
        throw new Error('Unexpected Wasm search structure size.');
    }
    if (Boolean(mod._wasm_is_threaded()) !== threaded) {
        throw new Error('Unexpected Wasm threading mode.');
    }
    return mod;
}

async function loadEngine(singleThreaded) {
    // Validate a tiny function returning i8x16.splat(0) before downloading
    // either SIMD bundle. The portable build also works without isolation.
    const simd = WebAssembly.validate(Uint8Array.of(
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123,
        3, 2, 1, 0, 10, 8, 1, 6, 0, 65, 0, 253, 15, 11,
    ));
    if (!simd) {
        const mod = await loadModule(new URL('./wasm/abalone_engine_st_scalar.js', import.meta.url), false);
        return { mod, threaded: false, mode: 'st', fallbackReason: 'WebAssembly SIMD is unavailable.' };
    }
    const canUseThreads = !singleThreaded && self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
    let fallbackReason = singleThreaded ? null : 'Cross-origin isolation or SharedArrayBuffer is unavailable.';
    if (canUseThreads) {
        try {
            const mod = await loadModule(new URL('./wasm/abalone_engine.js', import.meta.url), true);
            // The page can end a search early through the shared memory.
            const cancel = { memory: mod.HEAPU8.buffer, address: mod._wasm_cancel_flag() };
            return { mod, threaded: true, mode: 'mt', fallbackReason: null, cancel };
        } catch (err) {
            fallbackReason = err.message || String(err);
        }
    }
    const mod = await loadModule(new URL('./wasm/abalone_engine_st.js', import.meta.url), false);
    return { mod, threaded: false, mode: 'st', fallbackReason };
}

function withBuffers(mod, sizes, useBuffers) {
    const pointers = [];
    try {
        for (const size of sizes) {
            if (size === 0) {
                pointers.push(0);
                continue;
            }
            const ptr = mod._malloc(size);
            if (!ptr) throw new Error('Wasm memory allocation failed.');
            pointers.push(ptr);
        }
        // Fetch heap views only after allocating, and again after calling Wasm.
        return useBuffers(...pointers);
    } finally {
        for (const ptr of pointers) {
            if (ptr) mod._free(ptr);
        }
    }
}

function writeCells(mod, ptr, cells) {
    if (cells?.length !== CELL_COUNT || !Array.from(cells).every(cell => cell === 0 || cell === 1 || cell === 2)) {
        throw new Error('Expected 61 board cells with values from 0 to 2.');
    }
    mod.HEAPU8.set(cells, ptr);
}

function writeWeights(mod, ptr, weights) {
    if (weights?.length !== FEATURE_COUNT || !Array.from(weights).every(Number.isFinite)) {
        throw new Error('Expected nine finite evaluation weights.');
    }
    mod.HEAPF64.set(weights, ptr / Float64Array.BYTES_PER_ELEMENT);
}

function readMove(view, offset) {
    const count = view.getUint8(offset);
    if (count === 0) return null;
    const marbles = [];
    for (let i = 0; i < count; i++) marbles.push(view.getUint8(offset + 3 + i));
    return {
        count,
        dirIdx: view.getUint8(offset + 1),
        isInline: Boolean(view.getUint8(offset + 2)),
        marbles,
    };
}

function legalMoves(mod, { cells, player }) {
    return withBuffers(mod, [CELL_COUNT, MAX_MOVES * MOVE_SIZE], (cellsPtr, movesPtr) => {
        writeCells(mod, cellsPtr, cells);
        const count = mod._wasm_generate_legal_moves(cellsPtr, player, movesPtr);
        if (count < 0 || count > MAX_MOVES) throw new Error('Wasm legal move generation failed.');
        const view = new DataView(mod.HEAPU8.buffer, movesPtr, count * MOVE_SIZE);
        return { moves: Array.from({ length: count }, (_, i) => readMove(view, i * MOVE_SIZE)) };
    });
}

function applyMove(mod, { cells, scores, player, marbles, dirIdx }) {
    return withBuffers(mod, [CELL_COUNT, 8, 3, 2, 4, 4],
        (cellsPtr, scoresPtr, marblesPtr, pushedPtr, pushedCountPtr, pushoffPtr) => {
            writeCells(mod, cellsPtr, cells);
            mod.HEAP32.set([scores[0], scores[1]], scoresPtr / 4);
            const count = marbles?.length ?? 0;
            const validMarbles = count >= 1 && count <= 3 &&
                Array.from(marbles).every(index => Number.isInteger(index) && index >= 0 && index < CELL_COUNT);
            const validDirection = Number.isInteger(dirIdx) && dirIdx >= 0 && dirIdx < 6;
            if (validMarbles) mod.HEAPU8.set(marbles, marblesPtr);
            const legal = Boolean(mod._wasm_apply_move(
                cellsPtr, scoresPtr, player, marblesPtr, validMarbles ? count : 0,
                validDirection ? dirIdx : -1, pushedPtr, pushedCountPtr, pushoffPtr,
            ));
            const pushedCount = legal ? mod.HEAP32[pushedCountPtr / 4] : 0;
            return {
                legal,
                cells: Array.from(mod.HEAPU8.subarray(cellsPtr, cellsPtr + CELL_COUNT)),
                scores: [mod.HEAP32[scoresPtr / 4], mod.HEAP32[scoresPtr / 4 + 1]],
                pushed: Array.from(mod.HEAPU8.subarray(pushedPtr, pushedPtr + pushedCount)),
                pushoff: legal && Boolean(mod.HEAP32[pushoffPtr / 4]),
            };
        });
}

function evaluate(mod, { cells, blackScore, whiteScore, player, weights }) {
    return withBuffers(mod, [CELL_COUNT, FEATURE_COUNT * 8], (cellsPtr, weightsPtr) => {
        writeCells(mod, cellsPtr, cells);
        writeWeights(mod, weightsPtr, weights);
        const score = mod._wasm_evaluate_weighted(cellsPtr, blackScore, whiteScore, player, weightsPtr);
        if (!Number.isFinite(score)) throw new Error('Wasm evaluation failed.');
        return { score };
    });
}

function search(mod, {
    cells, blackScore, whiteScore, player, weights, depth, maxQuiescenceDepth,
    timeBudgetMs, remainingGameMoves, tieBreak, avoidMove, rootCandidateLimit = 0,
    checkImmediateWin, forceSerial, id, reportIterations,
}) {
    return withBuffers(mod, [CELL_COUNT, FEATURE_COUNT * 8, avoidMove ? MOVE_SIZE : 0, SEARCH_RESULT_SIZE],
        (cellsPtr, weightsPtr, avoidPtr, resultPtr) => {
            writeCells(mod, cellsPtr, cells);
            writeWeights(mod, weightsPtr, weights);
            if (avoidMove) {
                const { count, dirIdx, isInline, marbles } = avoidMove;
                mod.HEAPU8.set([
                    count, dirIdx, Number(Boolean(isInline)),
                    marbles[0] ?? 255, marbles[1] ?? 255, marbles[2] ?? 255,
                ], avoidPtr);
            }

            const t0 = performance.now();
            if (reportIterations) {
                mod.onIteration = result => self.postMessage({
                    id, iteration: { ...result, elapsedMs: performance.now() - t0 },
                });
            }
            let status;
            try {
                status = mod._wasm_search_weighted(
                    cellsPtr, blackScore, whiteScore, player, weightsPtr, depth, maxQuiescenceDepth,
                    Number(timeBudgetMs != null), Math.min(timeBudgetMs ?? 0, 0x7fffffff),
                    Number(remainingGameMoves != null), Math.min(remainingGameMoves ?? 0, 0x7fffffff),
                    Number(tieBreak === 'lexicographic'), avoidPtr, rootCandidateLimit,
                    Number(Boolean(checkImmediateWin)), Number(Boolean(forceSerial)), resultPtr, 0,
                );
            } finally {
                if (reportIterations) mod.onIteration = null;
            }
            const elapsedMs = performance.now() - t0;
            if (status !== 0) throw new Error('Wasm search failed.');

            const view = new DataView(mod.HEAPU8.buffer, resultPtr, SEARCH_RESULT_SIZE);
            return { result: {
                move: readMove(view, 32),
                score: view.getFloat64(0, true),
                nodes: view.getFloat64(8, true),
                completedDepth: view.getInt32(16, true),
                timedOut: Boolean(view.getInt32(20, true)),
                avoidanceApplied: Boolean(view.getInt32(24, true)),
                elapsedMs,
            } };
        });
}

self.onmessage = async (event) => {
    const { id, type } = event.data ?? {};
    try {
        const { mod, ...engine } = await (enginePromise ??= loadEngine(event.data?.singleThreaded));
        let response;
        switch (type) {
            case 'init': response = engine; break;
            case 'legalMoves': response = legalMoves(mod, event.data); break;
            case 'applyMove': response = applyMove(mod, event.data); break;
            case 'evaluate': response = evaluate(mod, event.data); break;
            case 'search': response = search(mod, event.data); break;
            default: throw new Error(`Unknown engine command '${type}'.`);
        }
        self.postMessage({ id, ok: true, ...response });
    } catch (err) {
        self.postMessage({ id, ok: false, error: err.message || String(err) });
    }
};
