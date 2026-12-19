import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { formatMoveNotation, INDEX_TO_POS } from '../abalone/static/session.js';

const BUNDLES = {
    mt: 'abalone_engine.js',
    st: 'abalone_engine_st.js',
    scalar: 'abalone_engine_st_scalar.js',
};
const CELL_COUNT = INDEX_TO_POS.length;
const FEATURE_COUNT = 9;
const MAX_MOVES = 256;
const MOVE_SIZE = 6;
const SEARCH_RESULT_SIZE = 40;
const ROOT_CANDIDATE_SIZE = 24;

async function loadEngine(engine, directory) {
    if (!Object.hasOwn(BUNDLES, engine)) throw new Error(`Unknown engine '${engine}'`);
    const url = directory ? pathToFileURL(resolve(directory, BUNDLES[engine])) :
        new URL(`../abalone/static/wasm/${BUNDLES[engine]}`, import.meta.url);
    const { default: createModule } = await import(url.href);
    const mod = await createModule({ print: console.error, printErr: console.error });
    mod._wasm_init();
    const threaded = Boolean(mod._wasm_is_threaded());
    if (threaded !== (engine === 'mt')) throw new Error('Unexpected Wasm threading mode');
    const result_struct_size = mod._wasm_search_result_size();
    const candidate_struct_size = mod._wasm_root_candidate_size();
    if (result_struct_size !== SEARCH_RESULT_SIZE || candidate_struct_size !== ROOT_CANDIDATE_SIZE) {
        throw new Error('Unexpected Wasm search structure size');
    }
    return { mod, threaded, result_struct_size, candidate_struct_size };
}

function withBuffers(mod, sizes, run) {
    const pointers = [];
    try {
        for (const size of sizes) {
            const ptr = size === 0 ? 0 : mod._malloc(size);
            if (size !== 0 && ptr === 0) throw new Error(`Wasm allocation of ${size} bytes failed`);
            pointers.push(ptr);
        }
        // Allocations and engine calls can grow memory. Fetch heap views at each use.
        return run(...pointers);
    } finally {
        for (const ptr of pointers) {
            if (ptr) mod._free(ptr);
        }
    }
}

function writeCells(mod, ptr, cells) {
    if (cells.length !== CELL_COUNT) throw new Error(`Expected ${CELL_COUNT} board cells`);
    mod.HEAPU8.set(cells, ptr);
}

function writeWeights(mod, ptr, weights) {
    if (weights.length !== FEATURE_COUNT) throw new Error(`Expected ${FEATURE_COUNT} weights`);
    mod.HEAPF64.set(weights, ptr / 8);
}

function readMove(view, offset) {
    const count = view.getUint8(offset);
    if (count === 0) return null;
    if (count > 3) throw new Error(`Invalid Wasm move count ${count}`);
    const dir_idx = view.getUint8(offset + 1);
    const is_inline = Boolean(view.getUint8(offset + 2));
    const marbles = Array.from({ length: count }, (_, index) => view.getUint8(offset + 3 + index));
    return { count, dir_idx, is_inline, marbles, notation: formatMoveNotation(marbles, dir_idx, is_inline) };
}

function legalMoves(mod, { cells, player }) {
    return withBuffers(mod, [CELL_COUNT, MAX_MOVES * MOVE_SIZE], (cellsPtr, movesPtr) => {
        writeCells(mod, cellsPtr, cells);
        const count = mod._wasm_generate_legal_moves(cellsPtr, player, movesPtr);
        if (count < 0 || count > MAX_MOVES) throw new Error('Wasm move generation failed');
        const view = new DataView(mod.HEAPU8.buffer, movesPtr, count * MOVE_SIZE);
        return { moves: Array.from({ length: count }, (_, index) => readMove(view, index * MOVE_SIZE)) };
    });
}

function applyMove(mod, { cells, scores, player, marbles, dir_idx }) {
    return withBuffers(mod, [CELL_COUNT, 8, 3, 2, 4, 4],
        (cellsPtr, scoresPtr, marblesPtr, pushedPtr, pushedCountPtr, pushoffPtr) => {
            writeCells(mod, cellsPtr, cells);
            if (scores.length !== 2) throw new Error('Expected two scores');
            mod.HEAP32.set(scores, scoresPtr / 4);
            const count = marbles.length;
            const validMarbles = count >= 1 && count <= 3 && marbles.every(
                index => Number.isInteger(index) && index >= 0 && index < CELL_COUNT,
            );
            if (validMarbles) mod.HEAPU8.set(marbles, marblesPtr);
            const legal = Boolean(mod._wasm_apply_move(
                cellsPtr, scoresPtr, player, marblesPtr, validMarbles ? count : 0, dir_idx,
                pushedPtr, pushedCountPtr, pushoffPtr,
            ));
            const view = new DataView(mod.HEAPU8.buffer);
            const pushedCount = legal ? view.getInt32(pushedCountPtr, true) : 0;
            return {
                legal,
                cells: Array.from(mod.HEAPU8.subarray(cellsPtr, cellsPtr + CELL_COUNT)),
                scores: [view.getInt32(scoresPtr, true), view.getInt32(scoresPtr + 4, true)],
                pushed: Array.from(mod.HEAPU8.subarray(pushedPtr, pushedPtr + pushedCount)),
                pushoff: legal && Boolean(view.getInt32(pushoffPtr, true)),
            };
        });
}

function evaluate(mod, { cells, black_score, white_score, player, weights }) {
    return withBuffers(mod, [CELL_COUNT, FEATURE_COUNT * 8], (cellsPtr, weightsPtr) => {
        writeCells(mod, cellsPtr, cells);
        writeWeights(mod, weightsPtr, weights);
        const score = mod._wasm_evaluate_weighted(cellsPtr, black_score, white_score, player, weightsPtr);
        if (!Number.isFinite(score)) throw new Error('Wasm evaluation failed');
        return { score };
    });
}

function search(mod, {
    cells, black_score, white_score, player, weights, depth, max_quiescence_depth = 0,
    time_budget_ms = null, remaining_game_moves = null, tie_break = 'lexicographic',
    avoid_move = null, root_candidate_limit = 0, check_immediate_win = 0, force_serial = 0,
}) {
    const candidateLimit = Math.min(Math.max(root_candidate_limit, 0), MAX_MOVES);
    return withBuffers(mod, [
        CELL_COUNT, FEATURE_COUNT * 8, avoid_move ? MOVE_SIZE : 0,
        SEARCH_RESULT_SIZE, candidateLimit * ROOT_CANDIDATE_SIZE,
    ], (cellsPtr, weightsPtr, avoidPtr, resultPtr, candidatesPtr) => {
        writeCells(mod, cellsPtr, cells);
        writeWeights(mod, weightsPtr, weights);
        if (avoid_move) {
            const { marbles, dir_idx, is_inline } = avoid_move;
            mod.HEAPU8.set([
                marbles.length, dir_idx, Number(Boolean(is_inline)),
                marbles[0] ?? 255, marbles[1] ?? 255, marbles[2] ?? 255,
            ], avoidPtr);
        }

        const started = performance.now();
        const status = mod._wasm_search_weighted(
            cellsPtr, black_score, white_score, player, weightsPtr, depth, max_quiescence_depth,
            Number(time_budget_ms != null), time_budget_ms ?? 0,
            Number(remaining_game_moves != null), remaining_game_moves ?? 0,
            Number(tie_break === 'lexicographic'), avoidPtr, candidateLimit,
            Number(Boolean(check_immediate_win)), Number(Boolean(force_serial)), resultPtr, candidatesPtr,
        );
        const elapsed_ms = performance.now() - started;
        if (status !== 0) throw new Error(`Wasm search failed (status ${status})`);

        const result = new DataView(mod.HEAPU8.buffer, resultPtr, SEARCH_RESULT_SIZE);
        const candidateCount = result.getInt32(28, true);
        if (candidateCount < 0 || candidateCount > candidateLimit) {
            throw new Error(`Invalid Wasm root candidate count ${candidateCount}`);
        }
        const candidates = new DataView(mod.HEAPU8.buffer, candidatesPtr, candidateCount * ROOT_CANDIDATE_SIZE);
        return {
            move: readMove(result, 32),
            score: result.getFloat64(0, true),
            nodes: result.getFloat64(8, true),
            completed_depth: result.getInt32(16, true),
            timed_out: Boolean(result.getInt32(20, true)),
            avoidance_applied: Boolean(result.getInt32(24, true)),
            elapsed_ms,
            root_candidates: Array.from({ length: candidateCount }, (_, index) => {
                const offset = index * ROOT_CANDIDATE_SIZE;
                return {
                    score: candidates.getFloat64(offset, true),
                    depth: candidates.getInt32(offset + 8, true),
                    move: readMove(candidates, offset + 12),
                };
            }),
        };
    });
}

const operations = { legal_moves: legalMoves, apply_move: applyMove, evaluate, search };

function runCase(mod, engine, testCase, index) {
    try {
        if (!Object.hasOwn(operations, testCase.op)) {
            throw new Error(`Unknown operation '${testCase.op}'`);
        }
        return operations[testCase.op](mod, testCase);
    } catch (error) {
        throw new Error(`${engine} case '${testCase.id ?? index}' (${testCase.op}): ${error.message}`, { cause: error });
    }
}

// A match keeps one engine alive per process. Shut down its worker pool before
// leaving Node, including after a failed case. A forced exit can race libuv.
const workers = new Set();
process.on('worker', worker => {
    workers.add(worker);
    worker.once('exit', () => workers.delete(worker));
});
try {
    const { values } = parseArgs({ options: {
        mode: { type: 'string' }, directory: { type: 'string' }, stream: { type: 'boolean' },
    } });
    const payload = values.stream ? null : JSON.parse(readFileSync(0, 'utf8'));
    const mode = values.mode ?? payload?.mode ?? 'mt';
    const { mod, ...metadata } = await loadEngine(mode, values.directory);
    if (values.stream) {
        const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
        for await (const line of lines) {
            const result = runCase(mod, mode, JSON.parse(line), 0);
            process.stdout.write(`${JSON.stringify(result)}\n`);
        }
    } else {
        const results = payload.cases.map((testCase, index) => runCase(mod, mode, testCase, index));
        process.stdout.write(`${JSON.stringify({ mode, ...metadata, results })}\n`);
    }
} catch (error) {
    console.error(error);
    process.exitCode = 1;
} finally {
    await Promise.all(Array.from(workers, worker => worker.terminate()));
}
