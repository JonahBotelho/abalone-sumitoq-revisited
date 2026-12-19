// Exercise the real browser session, worker protocol and Wasm fallback under Node.
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { Worker as NodeWorker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { BLACK, WHITE, BrowserGameSession, createLayout } from '../abalone/static/session.js';

if (!isMainThread) {
    globalThis.self = globalThis;
    self.postMessage = message => parentPort.postMessage(message);
    if (workerData.noSimd) {
        self.crossOriginIsolated = true;
        WebAssembly.validate = () => false;
    }
    await import(workerData.url);
    parentPort.on('message', data => self.onmessage({ data }));
} else {
    // Simulate both a desktop and a constrained device, including on one-core CI.
    Object.defineProperty(globalThis, 'navigator', { value: { hardwareConcurrency: 4 } });
    globalThis.document = { hidden: false };
    globalThis.fetch = async url => {
        try {
            const data = await readFile(url, 'utf8');
            return { ok: true, json: () => JSON.parse(data) };
        } catch {
            return { ok: false };
        }
    };
    globalThis.Worker = class {
        constructor(url) {
            this.thread = new NodeWorker(new URL(import.meta.url), { workerData: { url: url.href } });
            this.thread.on('message', data => this.onmessage({ data }));
            this.thread.on('error', error => this.onerror(error));
        }
        postMessage(data) { this.thread.postMessage(data); }
        terminate() { this.thread.terminate(); }
    };

    // A browser can offer shared memory without supporting SIMD.
    const url = new URL('../abalone/static/engine-worker.js', import.meta.url);
    const portable = new NodeWorker(new URL(import.meta.url), { workerData: { url: url.href, noSimd: true } });
    try {
        portable.postMessage({ id: 1, type: 'init' });
        const [info] = await once(portable, 'message');
        assert(info.ok, info.error);
        assert.equal(info.threaded, false);
        assert.match(info.fallbackReason, /SIMD/);
        portable.postMessage({ id: 2, type: 'legalMoves', cells: createLayout('standard'), player: BLACK });
        const [legal] = await once(portable, 'message');
        assert(legal.ok, legal.error);
        assert(legal.moves.length > 0);
    } finally {
        await portable.terminate();
    }

    const session = new BrowserGameSession();
    try {
        await session.init();
        const agentId = 'tournament-belgian-3';
        const agent = session.agents.get(agentId);
        const config = {
            mode: 'hva', human_side: WHITE, black_ai_id: agentId, white_ai_id: agentId,
            board_layout: 'belgian_daisy', ai_depth: 4, max_moves: 80,
        };

        {
            assert.equal((await session.configure({ ...config, ai_depth: 25 })).ok, true);
            let count = 0, continuations = 0;
            for (const layout of ['standard', 'belgian_daisy', 'german_daisy']) {
                await session.configure({ board_layout: layout });
                await session.reset();
                const root = createLayout(layout);
                const { moves } = await session._legalMoves();
                const first = await session.applyAgentMove();
                assert.equal(first.search.decision_source, 'opening_book');
                assert.equal(first.search.completed_depth, 25);
                assert.equal(first.search.nodes, 0);
                const afterFirst = session.cells;
                count++;
                for (const { marbles, dirIdx } of moves) {
                    const child = await session.engine.request('applyMove', {
                        cells: root, scores: [0, 0], player: BLACK, marbles, dirIdx,
                    });
                    assert(child.legal);
                    session.cells = Uint8Array.from(child.cells);
                    session.scores = child.scores;
                    const reply = await session._bookResult(agent, 25, 79, null);
                    assert(reply?.move, `Missing reply for ${layout} ${marbles}/${dirIdx}`);
                    assert.equal(reply.completedDepth, 25);
                    count++;
                }
                if (session.openingBook.covered_plies === 3) {
                    session.cells = afterFirst;
                    const replies = await session._legalMoves();
                    session.currentPlayer = BLACK;
                    for (const { marbles, dirIdx } of replies.moves) {
                        const child = await session.engine.request('applyMove', {
                            cells: afterFirst, scores: [0, 0], player: WHITE, marbles, dirIdx,
                        });
                        assert(child.legal);
                        session.cells = Uint8Array.from(child.cells);
                        session.scores = child.scores;
                        const second = await session._bookResult(agent, 25, 78, null);
                        assert.equal(second?.completedDepth, 25, `Missing continuation for ${layout}`);
                        continuations++;
                    }
                }
            }
            assert.equal(count, 179);
            assert.equal(count + continuations, Object.keys(session.openingBook.entries).length);

            // Check the eligibility and fallback paths on a real, covered position.
            await session.reset();
            assert.equal((await session._bookResult(agent, 25, 80, null)).completedDepth, 25);
            assert.equal(await session._bookResult(agent, 25, 34, null), null);
            assert.equal(await session._bookResult(agent, 25, 80, {}), null);
            assert.equal(await session._bookResult({ ...agent, tie_break: 'first' }, 25, 80, null), null);
            assert.equal(await session._bookResult({ ...agent, weights: [] }, 25, 80, null), null);
            assert.equal(await session._bookResult({ ...agent, network: null }, 25, 80, null), null);
            assert.equal(await session._bookResult(agent, 1, 80, null), null);
            const book = session.openingBook;
            const key = `${BLACK}:0:0:${session.cells.join('')}`;
            assert(book.entries[key]);
            for (const entry of [null, { move: 'invalid', score: 1 }, { ...book.entries[key], score: Infinity }]) {
                session.openingBook = { settings: book.settings, entries: { [key]: entry } };
                assert.equal(await session._bookResult(agent, 25, 80, null), null);
            }
            session.openingBook = null;
            assert.equal((await session.applyAgentMove()).search.decision_source, 'opening_random');
            session.openingBook = book;
            await session.configure({ mode: 'ava' });
            await session.reset();
            assert.equal((await session.applyAgentMove()).search.decision_source, 'opening_random');
            await session.configure({ mode: 'hva', human_side: BLACK });
            await session.reset();
            const state = await session.getState();
            assert.equal(session.ponder, null, 'Book replies need no background search');
            assert((await session.applyHumanMove(state.legal_moves[0])).ok);
            assert.equal((await session.applyAgentMove()).search.decision_source, 'opening_book');
        }

        async function humanTurn(override = {}) {
            assert.equal((await session.configure({ ...config, ...override })).ok, true);
            await session.reset();
            assert.equal((await session.applyAgentMove()).search.decision_source, 'opening_random');
            return session.getState();
        }
        async function findMoves(job) {
            const { moves, payload } = await session._legalMoves();
            let hit, miss;
            for (let i = 0; i < moves.length; ++i) {
                const { cells } = await session.engine.request('applyMove', {
                    cells: session.cells, scores: session.scores, player: WHITE, ...moves[i],
                });
                if (job.replies.some(reply => reply.cells.join('') === cells.join(''))) hit = payload[i];
                else miss = payload[i];
                if (hit && miss) break;
            }
            assert(hit && miss);
            return { hit, miss };
        }
        async function predictions() {
            const state = await humanTurn();
            const job = session.ponder;
            assert.equal(state.engine.pondering, true);
            assert.equal(job.engine.singleThreaded, true);
            await session.getState();
            assert.equal(session.ponder, job, 'A refresh must not restart the background search');
            for (let i = 0; i < 500 && session.pondering; i++) await delay(10);
            assert.equal(session.pondering, false, 'The background worker should exit after its replies');
            assert.equal(job.replies.length, 2);
            return findMoves(job);
        }

        const { hit } = await predictions();
        assert((await session.applyHumanMove(hit)).ok);
        const used = await session.applyAgentMove();
        assert.equal(used.search.decision_source, 'ponder');
        assert.equal(used.search.completed_depth, 4);
        assert.equal(used.search.nodes, 0);
        assert(used.search.ponder_nodes > 0);
        assert.equal(session.ponderHit, null);

        // The same board with a different restriction or move limit must be searched.
        for (const change of ['avoid', 'limit']) {
            const { hit: nextHit } = await predictions();
            assert((await session.applyHumanMove(nextHit)).ok);
            const turn = session._aiTurn(BLACK, session.moveHistory.length);
            if (change === 'limit') turn.remainingGameMoves--;
            const avoid = change === 'avoid' ? session.ponderHit.result.move : null;
            assert.equal(await session._takePonder(turn, avoid), null);
            assert.equal(session.ponderHit, null);
        }

        const { miss } = await predictions();
        assert((await session.applyHumanMove(miss)).ok);
        assert.equal((await session.applyAgentMove()).search.decision_source, 'search');

        // Interrupt a real high-cap search after receiving an iteration. Force
        // the live clock to expire so the completed background depth must win.
        await humanTurn({ ai_depth: 25, max_moves: 34 });
        const job = session.ponder;
        for (let i = 0; i < 500 && !(job.replies[0]?.result.completedDepth >= 7); i++) await delay(10);
        assert(job.replies[0]?.result.completedDepth >= 7);
        assert(job.engine?.busySearch);
        const interrupted = await findMoves(job);
        assert((await session.applyHumanMove(interrupted.hit)).ok);
        const completed = session.ponderHit.result.completedDepth;
        assert(completed >= 7 && completed < 25);
        const search = session._search;
        session._search = (engine, turn, position, ms, avoid) => search.call(session, engine, turn, position, 0, avoid);
        const partial = await session.applyAgentMove();
        session._search = search;
        assert.equal(partial.search.decision_source, 'ponder');
        assert.equal(partial.search.completed_depth, completed);
        assert.equal(partial.search.timed_out, true);

        for (const invalidate of ['togglePause', 'undo', 'configure', 'reset', 'resign']) {
            await humanTurn();
            const worker = session.ponder.engine;
            await session[invalidate]();
            assert.equal(worker.worker, null, invalidate);
            assert.equal(session.ponder, null, invalidate);
            assert.equal(session.ponderHit, null, invalidate);
        }
        await humanTurn({ ponder: false });
        assert.equal(session.ponder, null);
        await humanTurn({ ponder: true, player1_time_per_turn_s: 0 });
        assert.equal(session.ponder, null);
        await humanTurn({ ponder: true, player1_time_per_turn_s: 30, max_moves: 2 });
        assert.equal(session.ponder, null);
        globalThis.document.hidden = true;
        await humanTurn({ ponder: true });
        assert.equal(session.ponder, null);
        globalThis.document.hidden = false;
        globalThis.navigator.hardwareConcurrency = 1;
        await humanTurn({ ponder: true });
        assert.equal(session.ponder, null);
    } finally {
        session.cancelPonder();
        session.engine?.dispose();
    }
}
