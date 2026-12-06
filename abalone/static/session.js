export const BLACK = 1;
export const WHITE = 2;
export const EMPTY = 0;
export const ROWS = 'abcdefghi';
export const DIRECTIONS = [[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [-1, -1]];
export const DIRECTION_NAMES = ['E', 'W', 'NW', 'SE', 'NE', 'SW'];

export function posStr([row, col]) {
    return `${ROWS[row]}${col}`;
}

export const ORDERED_VALID_POSITIONS = Array.from(ROWS).flatMap((_, row) => {
    const firstCol = Math.max(1, row - 3);
    const lastCol = Math.min(9, 5 + row);
    return Array.from({ length: lastCol - firstCol + 1 }, (_, col) => [row, firstCol + col]);
});
export const INDEX_TO_POS = ORDERED_VALID_POSITIONS.map(posStr);
export const POS_TO_INDEX = Object.fromEntries(INDEX_TO_POS.map((pos, index) => [pos, index]));

export const LAYOUTS = {
    standard: [
        [
            [0, 1], [0, 2], [0, 3], [0, 4], [0, 5],
            [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6],
            [2, 3], [2, 4], [2, 5],
        ],
        [
            [6, 5], [6, 6], [6, 7],
            [7, 4], [7, 5], [7, 6], [7, 7], [7, 8], [7, 9],
            [8, 5], [8, 6], [8, 7], [8, 8], [8, 9],
        ],
    ],
    belgian_daisy: [
        [
            [0, 1], [0, 2], [1, 1], [1, 2], [1, 3], [2, 2], [2, 3],
            [6, 7], [6, 8], [7, 7], [7, 8], [7, 9], [8, 8], [8, 9],
        ],
        [
            [0, 4], [0, 5], [1, 4], [1, 5], [1, 6], [2, 5], [2, 6],
            [6, 4], [6, 5], [7, 4], [7, 5], [7, 6], [8, 5], [8, 6],
        ],
    ],
    german_daisy: [
        [
            [1, 1], [1, 2], [2, 1], [2, 2], [2, 3], [3, 2], [3, 3],
            [5, 7], [5, 8], [6, 7], [6, 8], [6, 9], [7, 8], [7, 9],
        ],
        [
            [1, 5], [1, 6], [2, 5], [2, 6], [2, 7], [3, 6], [3, 7],
            [5, 3], [5, 4], [6, 3], [6, 4], [6, 5], [7, 4], [7, 5],
        ],
    ],
};

export function createLayout(layout) {
    const [black, white] = LAYOUTS[layout];
    const cells = new Uint8Array(INDEX_TO_POS.length);
    for (const pos of black) cells[POS_TO_INDEX[posStr(pos)]] = BLACK;
    for (const pos of white) cells[POS_TO_INDEX[posStr(pos)]] = WHITE;
    return cells;
}

export function formatMoveNotation(marblesIdx, dirIdx, isInline, pushed = false) {
    const count = marblesIdx.length;
    const ordered = Array.from(marblesIdx);
    if (isInline) {
        const [dr, dc] = DIRECTIONS[dirIdx];
        const projection = index => {
            const [row, col] = ORDERED_VALID_POSITIONS[index];
            return row * dr + col * dc;
        };
        ordered.sort((a, b) => projection(a) - projection(b));
        const [row, col] = ORDERED_VALID_POSITIONS[ordered[count - 1]];
        const goal = posStr([row + dr, col + dc]);
        return `${count}:${INDEX_TO_POS[ordered[0]]}${goal}${pushed ? '*' : ''}`;
    }
    ordered.sort((a, b) => a - b);
    return `${count}:${INDEX_TO_POS[ordered[0]]}-${INDEX_TO_POS[ordered[count - 1]]}>${DIRECTION_NAMES[dirIdx]}`;
}

function otherSide(player) {
    return player === BLACK ? WHITE : BLACK;
}

function colorMap(black, white) {
    return { [BLACK]: black, [WHITE]: white };
}

function integerValue(value, label, truncate = false) {
    if (typeof value === 'boolean') return Number(value);
    if (typeof value === 'string' && /^[+-]?\d(?:_?\d)*$/.test(value.trim())) {
        value = Number(value.replaceAll('_', ''));
    }
    if (truncate && Number.isFinite(value)) value = Math.trunc(value);
    if (!Number.isInteger(value)) throw new Error(`${label} must be an integer.`);
    return value;
}

function nonNegativeInteger(value, label, optional = false) {
    if (optional && (value === null || (typeof value === 'string' && !value.trim()))) return null;
    const result = integerValue(value, label, !optional);
    if (result < 0) throw new Error(`${label} must be non-negative.`);
    return result;
}

function mergeConfig(config, payload, agents) {
    if (payload === null) return { ...config };
    if (typeof payload !== 'object' || Array.isArray(payload)) throw new Error('Config payload must be an object.');
    const next = { ...config };
    for (const key of Object.keys(config)) {
        if (!Object.hasOwn(payload, key)) continue;
        const value = payload[key];
        const raw = value === null ? 'None' : String(value);
        const normalized = typeof value === 'string' ? value.trim().toLowerCase() : null;
        switch (key) {
            case 'mode':
                if (!['hvh', 'hva', 'ava'].includes(normalized)) throw new Error(`Unsupported mode '${raw}'.`);
                next[key] = normalized;
                break;
            case 'human_side':
                if (['black', 'b', '1'].includes(normalized) || value === BLACK || value === true) next[key] = BLACK;
                else if (['white', 'w', '2'].includes(normalized) || value === WHITE) next[key] = WHITE;
                else if (Number.isInteger(value) || value === false) {
                    throw new Error('human_side must be 1 (black) or 2 (white).');
                } else throw new Error(`Unsupported human side '${raw}'.`);
                break;
            case 'ai_depth': {
                const useDefault = value === null || ['', 'default', 'preset', 'agent'].includes(normalized);
                const depth = useDefault ? null : integerValue(value, key);
                if (depth !== null && (depth < 1 || depth > 10)) {
                    throw new Error('ai_depth must be between 1 and 10.');
                }
                next[key] = depth;
                break;
            }
            case 'black_ai_depth':
            case 'white_ai_depth':
                next[key] = nonNegativeInteger(value, key, true);
                break;
            case 'black_ai_id':
            case 'white_ai_id': {
                const id = raw.trim();
                if (typeof value !== 'string' || !agents.has(id)) throw new Error(`Unknown AI agent '${id}'.`);
                next[key] = id;
                break;
            }
            case 'board_layout':
                if (!Object.hasOwn(LAYOUTS, normalized)) throw new Error(`Unsupported board layout '${raw}'.`);
                next[key] = normalized;
                break;
            default:
                next[key] = nonNegativeInteger(value, key);
        }
    }
    return next;
}

function parseMove(payload) {
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
        throw new Error('Move payload must be an object.');
    }
    const { marbles, direction } = payload;
    if (!Array.isArray(marbles)) throw new Error("'marbles' must be a list of positions.");
    if (marbles.length < 1 || marbles.length > 3) throw new Error('Move must contain between 1 and 3 marbles.');
    if (new Set(marbles).size !== marbles.length) throw new Error('Move contains duplicate marbles.');
    if (!Array.isArray(direction) || direction.length !== 2) throw new Error("'direction' must be a two-item list.");

    const positions = marbles.map(pos => String(pos).trim().toLowerCase().slice(0, 2));
    if (positions.some(pos => !/^[a-i]\d$/.test(pos))) throw new Error('Malformed move payload.');
    let dr, dc;
    try {
        [dr, dc] = direction.map(delta => integerValue(delta, 'direction', true));
    } catch {
        throw new Error('Malformed move payload.');
    }
    return {
        marbles: positions.map(pos => POS_TO_INDEX[pos] ?? -1).sort((a, b) => a - b),
        dirIdx: DIRECTIONS.findIndex(([r, c]) => r === dr && c === dc),
    };
}

function movePayload(move) {
    return {
        marbles: move.marbles.map(index => INDEX_TO_POS[index]),
        direction: [...DIRECTIONS[move.dirIdx]],
        notation: formatMoveNotation(move.marbles, move.dirIdx, move.isInline),
        is_inline: move.isInline,
    };
}

function movedPositions(move, pushed) {
    const [dr, dc] = DIRECTIONS[move.dirIdx];
    const destinations = [...move.marbles, ...pushed].map(index => {
        const [row, col] = ORDERED_VALID_POSITIONS[index];
        return posStr([row + dr, col + dc]);
    });
    return [...new Set(destinations.filter(pos => Object.hasOwn(POS_TO_INDEX, pos)))].sort();
}

export class EngineClient {
    constructor() {
        this.nextId = 0;
        this.pending = new Map();
        this.busySearch = false;
        this._spawnWorker();
    }

    _spawnWorker() {
        const worker = new Worker(new URL('./engine-worker.js', import.meta.url), { type: 'module' });
        this.worker = worker;
        this.status = { ready: false, threaded: false, mode: null, fallbackReason: null };
        worker.onmessage = ({ data }) => {
            if (worker !== this.worker) return;
            const pending = this.pending.get(data.id);
            if (!pending) return;
            this.pending.delete(data.id);
            if (pending.type === 'search') this.busySearch = false;
            if (data.ok) pending.resolve(data);
            else pending.reject(new Error(data.error));
        };
        const fail = error => {
            if (worker !== this.worker) return;
            this._stopWorker(error);
        };
        worker.onerror = event => fail(new Error(event.message || 'Engine worker failed.'));
        worker.onmessageerror = () => fail(new Error('Could not read the engine worker response.'));

        this.initialized = this.request('init').then(({ threaded, mode, fallbackReason }) => {
            if (worker === this.worker) this.status = { ready: true, threaded, mode, fallbackReason };
        });
        // Session initialization observes failures; replacements can initialize in the background.
        this.initialized.catch(() => {});
    }

    request(type, payload = {}) {
        if (!this.worker) this._spawnWorker();
        if (type === 'search' && this.busySearch) return Promise.reject(new Error('A search is already running.'));
        const id = ++this.nextId;
        return new Promise((resolve, reject) => {
            this.pending.set(id, { type, resolve, reject });
            if (type === 'search') this.busySearch = true;
            try {
                this.worker.postMessage({ ...payload, id, type });
            } catch (error) {
                this.pending.delete(id);
                if (type === 'search') this.busySearch = false;
                reject(error);
            }
        });
    }

    _stopWorker(error) {
        this.worker.terminate();
        this.worker = null;
        this.status = { ...this.status, ready: false };
        this.busySearch = false;
        for (const { reject } of this.pending.values()) reject(error);
        this.pending.clear();
    }

    cancelInFlightSearch() {
        if (!this.busySearch) return;
        this._stopWorker(new Error('Search cancelled.'));
        this._spawnWorker();
    }
}

export class BrowserGameSession {
    constructor() {
        this.generation = 0;
        this.initialTimeMs = 10 * 60 * 1000;
        this.initialized = null;
        this.turnAction = null;
        this.legalCache = null;
    }

    init() {
        return this.initialized ??= this._initialize();
    }

    async _initialize() {
        const response = await fetch(new URL('./agents.json', import.meta.url));
        if (!response.ok) throw new Error(`Could not load agents (${response.status}).`);
        const registry = await response.json();
        this.agents = new Map(registry.agents.map(agent => [agent.id, agent]));
        this.availableAgents = registry.agents.map(({ weights, ...metadata }) => metadata);
        this.config = {
            mode: 'hvh',
            human_side: BLACK,
            ai_depth: null,
            black_ai_depth: null,
            white_ai_depth: null,
            black_ai_id: registry.default_black_ai_id,
            white_ai_id: registry.default_white_ai_id,
            board_layout: 'standard',
            game_time_ms: 30 * 60 * 1000,
            max_moves: 500,
            player1_time_per_turn_s: 30,
            player2_time_per_turn_s: 30,
        };
        this._setupBoard(this.initialTimeMs, false);
        this.engine = new EngineClient();
        await this.engine.initialized;
        await this._legalMoves();
    }

    get controllers() {
        if (this.config.mode === 'hvh') return colorMap('human', 'human');
        if (this.config.mode === 'ava') return colorMap('ai', 'ai');
        return { [this.config.human_side]: 'human', [otherSide(this.config.human_side)]: 'ai' };
    }

    get currentController() {
        return this.controllers[this.currentPlayer];
    }

    _startTurn(player, now = performance.now()) {
        this.currentPlayer = player;
        this.lastClockUpdateMs = now;
        this.turnStartPerfMs = now;
        this.turnStartEpochMs = Date.now();
    }

    _setupBoard(perPlayerTimeMs, started) {
        this.cells = createLayout(this.config.board_layout);
        this.scores = [0, 0];
        this.moveHistory = [];
        this.timeLeftMs = colorMap(perPlayerTimeMs, perPlayerTimeMs);
        this.timeUsedMs = colorMap(0, 0);
        this.paused = false;
        this.pauseStartPerfMs = null;
        this.started = started;
        this.resignWinner = null;
        this._startTurn(BLACK);
    }

    _gameEnd() {
        if (this.resignWinner !== null) return { reason: 'resign', winner: this.resignWinner };
        if (this.scores[0] >= 6) return { reason: 'score', winner: BLACK };
        if (this.scores[1] >= 6) return { reason: 'score', winner: WHITE };

        let reason;
        if (this.timeLeftMs[BLACK] + this.timeLeftMs[WHITE] <= 0) reason = 'timeout';
        else if (this.config.max_moves > 0 && this.moveHistory.length >= this.config.max_moves) reason = 'max_moves';
        else return null;

        if (this.scores[0] !== this.scores[1]) return { reason, winner: this.scores[0] > this.scores[1] ? BLACK : WHITE };
        const tiebreak = 'least_total_time';
        if (this.timeUsedMs[BLACK] < this.timeUsedMs[WHITE]) return { reason, winner: BLACK, tiebreak };
        if (this.timeUsedMs[WHITE] < this.timeUsedMs[BLACK]) return { reason, winner: WHITE, tiebreak };
        return { reason, winner: null };
    }

    _tickClock(now = performance.now()) {
        if (this.started && !this.paused && !this._gameEnd()) {
            const elapsed = Math.max(0, now - this.lastClockUpdateMs);
            const player = this.currentPlayer;
            this.timeUsedMs[player] += elapsed;
            this.timeLeftMs[player] = Math.max(0, this.timeLeftMs[player] - elapsed);
        }
        this.lastClockUpdateMs = now;
    }

    _turnLimitMs() {
        const seconds = this.currentPlayer === BLACK ? this.config.player1_time_per_turn_s : this.config.player2_time_per_turn_s;
        return seconds * 1000;
    }

    _tickTurn() {
        const now = performance.now();
        this._tickClock(now);
        const limit = this._turnLimitMs();
        if (this.started && !this.paused && limit > 0 && !this._gameEnd() && now - this.turnStartPerfMs >= limit) {
            this._invalidateTurn();
            this._startTurn(otherSide(this.currentPlayer), now);
        }
    }

    _invalidateTurn() {
        this.generation++;
        this.turnAction = null;
        if (this.engine.busySearch) this.legalCache = null;
        this.engine.cancelInFlightSearch();
    }

    _legalMoves() {
        const { cells, currentPlayer: player } = this;
        if (this.legalCache?.cells === cells && this.legalCache.player === player) return this.legalCache.promise;

        const cache = { cells, player };
        cache.promise = this.engine.request('legalMoves', { cells, player }).then(({ moves }) => {
            return { moves, payload: moves.map(movePayload) };
        }).catch(error => {
            if (this.legalCache === cache) this.legalCache = null;
            throw error;
        });
        this.legalCache = cache;
        return cache.promise;
    }

    async getState() {
        this._tickTurn();
        // A pending refresh can overlap a reset, configuration change, or turn advance.
        for (;;) {
            const generation = this.generation;
            const { cells, currentPlayer } = this;
            const controllers = this.controllers;
            let legalMoves = [];
            if (!this._gameEnd() && !this.paused && controllers[currentPlayer] === 'human') {
                try {
                    ({ payload: legalMoves } = await this._legalMoves());
                } catch (error) {
                    if (generation === this.generation && cells === this.cells) throw error;
                    continue;
                }
                if (generation !== this.generation || cells !== this.cells) continue;
            }
            const end = this._gameEnd();
            const lastMove = this.moveHistory.at(-1);
            const marbleCounts = colorMap(0, 0);
            for (const cell of cells) {
                if (cell !== EMPTY) marbleCounts[cell]++;
            }
            return {
                cells: Object.fromEntries(INDEX_TO_POS.map((pos, index) => [pos, cells[index]])),
                current_player: currentPlayer,
                current_controller: controllers[currentPlayer],
                controllers,
                ...this.config,
                available_agents: this.availableAgents,
                score: colorMap(...this.scores),
                game_over: Boolean(end),
                winner: end?.winner ?? null,
                game_over_reason: end?.reason ?? null,
                winner_tiebreak: end?.tiebreak ?? null,
                legal_moves: end ? [] : legalMoves.map(move => ({
                    ...move, marbles: [...move.marbles], direction: [...move.direction],
                })),
                history: this.moveHistory.map(({ history }) => ({ ...history, search: history.search && { ...history.search } })),
                last_move_marbles: lastMove ? [...lastMove.movedTo] : [],
                last_move_direction: lastMove ? [...DIRECTIONS[lastMove.move.dirIdx]] : [],
                marble_counts: marbleCounts,
                time_left_ms: colorMap(Math.floor(this.timeLeftMs[BLACK]), Math.floor(this.timeLeftMs[WHITE])),
                time_used_ms: colorMap(Math.floor(this.timeUsedMs[BLACK]), Math.floor(this.timeUsedMs[WHITE])),
                paused: this.paused,
                initial_time_ms: this.initialTimeMs,
                turn_start_ms: this.turnStartEpochMs,
                started: this.started,
                engine: { ...this.engine.status },
            };
        }
    }

    async configure(payload = null) {
        let config;
        try {
            config = mergeConfig(this.config, payload, this.agents);
        } catch (error) {
            return { error: error.message };
        }
        this._invalidateTurn();
        this.config = config;
        return { ok: true, config: { ...config }, available_agents: this.availableAgents };
    }

    async reset() {
        this._invalidateTurn();
        const gameTime = this.config.game_time_ms > 0 ? this.config.game_time_ms : this.initialTimeMs;
        this._setupBoard(Math.floor(gameTime / 2), true);
        await this._legalMoves();
        return { ok: true };
    }

    async undo() {
        this._invalidateTurn();
        const entry = this.moveHistory.pop();
        if (!entry) return { error: 'Nothing to undo' };
        this.cells = entry.cells;
        this.scores = entry.scores;
        this.timeLeftMs = entry.timeLeftMs;
        this.timeUsedMs = entry.timeUsedMs;
        this._startTurn(entry.history.player);
        if (this.paused) this.pauseStartPerfMs = this.turnStartPerfMs;
        await this._legalMoves();
        return { ok: true };
    }

    async togglePause() {
        this._tickClock();
        const now = performance.now();
        this.paused = !this.paused;
        if (this.paused) {
            this.pauseStartPerfMs = now;
            this._invalidateTurn();
        } else {
            const duration = now - this.pauseStartPerfMs;
            this.turnStartPerfMs += duration;
            this.turnStartEpochMs += Math.floor(duration);
            this.pauseStartPerfMs = null;
        }
        this.lastClockUpdateMs = now;
        return { ok: true, paused: this.paused };
    }

    async resign() {
        if (this._gameEnd()) return { error: 'Game is already over' };
        this._invalidateTurn();
        this.resignWinner = otherSide(this.currentPlayer);
        return { ok: true, winner: this.resignWinner };
    }

    async _runTurn(controller, run) {
        this._tickTurn();
        if (this._gameEnd()) return { error: 'Game is over' };
        if (this.paused) return { error: 'Game is paused' };
        if (this.currentController !== controller) return { error: `It is ${controller === 'ai' ? 'a human' : 'an AI'}-controlled turn.` };
        if (this.turnAction) return { error: 'A move is already in progress.' };

        const action = { generation: this.generation, player: this.currentPlayer };
        this.turnAction = action;
        try {
            return await run(action);
        } catch (error) {
            return { error: action.generation === this.generation ? error.message : 'Turn changed.' };
        } finally {
            if (this.turnAction === action) this.turnAction = null;
        }
    }

    async applyHumanMove(payload) {
        return this._runTurn('human', async action => {
            const input = parseMove(payload);
            const { moves } = await this._legalMoves();
            const move = moves.find(candidate => candidate.dirIdx === input.dirIdx &&
                candidate.count === input.marbles.length && candidate.marbles.every((index, i) => index === input.marbles[i]));
            return this._applyMove(action, input, move, 'human');
        });
    }

    _repeatMoveToAvoid() {
        for (let index = this.moveHistory.length - 2; index >= 0; index--) {
            const entry = this.moveHistory[index];
            if (entry.history.player === this.currentPlayer &&
                    entry.scores.every((score, side) => score === this.scores[side]) &&
                    entry.cells.every((cell, pos) => cell === this.cells[pos])) {
                return entry.move;
            }
        }
        return null;
    }

    async applyAgentMove() {
        return this._runTurn('ai', async action => {
            const isBlack = action.player === BLACK;
            const agent = this.agents.get(isBlack ? this.config.black_ai_id : this.config.white_ai_id);
            const override = isBlack ? this.config.black_ai_depth : this.config.white_ai_depth;
            const remainingGameMoves = this.config.max_moves > 0 ? this.config.max_moves - this.moveHistory.length : null;
            const depth = Math.min(override ?? this.config.ai_depth ?? agent.default_depth, remainingGameMoves ?? Infinity);
            const turnLimit = this._turnLimitMs();
            const elapsed = Math.max(0, Math.floor(performance.now() - this.turnStartPerfMs));
            const timeBudgetMs = turnLimit > 0 ? Math.max(0, turnLimit - elapsed - 100) : null;

            let result;
            let decisionSource;
            if (isBlack && this.moveHistory.length === 0) {
                const t0 = performance.now();
                const { moves } = await this._legalMoves();
                result = {
                    move: moves[Math.floor(Math.random() * moves.length)] ?? null,
                    score: 0, nodes: 0, elapsedMs: performance.now() - t0, completedDepth: 0, timedOut: false,
                };
                decisionSource = 'opening_random';
            } else {
                ({ result } = await this.engine.request('search', {
                    cells: this.cells,
                    blackScore: this.scores[0],
                    whiteScore: this.scores[1],
                    player: action.player,
                    weights: agent.weights,
                    depth,
                    maxQuiescenceDepth: agent.max_quiescence_depth,
                    timeBudgetMs,
                    remainingGameMoves,
                    tieBreak: agent.tie_break,
                    avoidMove: this._repeatMoveToAvoid(),
                    rootCandidateLimit: 0,
                    checkImmediateWin: 1,
                    forceSerial: false,
                }));
                if (result.timedOut) decisionSource = result.completedDepth ? 'timeout_partial' : 'timeout_fallback_partial';
                else if (result.completedDepth === 0) decisionSource = 'fallback';
                else decisionSource = result.avoidanceApplied ? 'repeat_avoidance' : 'search';
            }

            if (action.generation !== this.generation) return { error: 'Turn changed.' };
            const { move } = result;
            if (!move) return { error: 'Agent produced invalid move: Move is missing.' };
            const search = {
                notation: formatMoveNotation(move.marbles, move.dirIdx, move.isInline),
                score: result.score,
                nodes: result.nodes,
                elapsed_ms: Math.round(result.elapsedMs * 1000) / 1000,
                depth,
                completed_depth: result.completedDepth,
                decision_source: decisionSource,
                timed_out: result.timedOut,
                time_budget_ms: timeBudgetMs,
                agent_id: agent.id,
                agent_label: agent.label,
            };
            return this._applyMove(action, move, move, 'ai', search);
        });
    }

    async _applyMove(action, input, move, source, search = null) {
        if (action.generation !== this.generation) return { error: 'Turn changed.' };
        const { player } = action;
        const applied = await this.engine.request('applyMove', {
            cells: this.cells, scores: this.scores, player, marbles: input.marbles, dirIdx: input.dirIdx,
        });
        if (action.generation !== this.generation) return { error: 'Turn changed.' };
        if (!applied.legal || !move) {
            return { error: source === 'ai' ? 'Agent produced invalid move: Illegal move.' : 'Illegal move.' };
        }

        const now = performance.now();
        this._tickClock(now);
        const result = { pushed: applied.pushed.map(index => INDEX_TO_POS[index]), pushoff: applied.pushoff };
        const notation = formatMoveNotation(move.marbles, move.dirIdx, move.isInline, result.pushed.length > 0);
        const history = {
            notation, player, pushoff: result.pushoff, source, search,
            agent_id: search?.agent_id ?? null,
            agent_label: search?.agent_label ?? null,
            duration_ms: Math.round(Math.max(0, now - this.turnStartPerfMs)),
        };
        this.moveHistory.push({
            move, history, movedTo: movedPositions(move, applied.pushed),
            cells: this.cells, scores: this.scores,
            timeLeftMs: { ...this.timeLeftMs }, timeUsedMs: { ...this.timeUsedMs },
        });
        this.cells = Uint8Array.from(applied.cells);
        this.scores = applied.scores;
        this._startTurn(otherSide(player), now);
        // The move is committed. If this refresh fails, getState can retry it.
        this._legalMoves().catch(() => {});
        return {
            ok: true, player, notation, result, source, search: search && { ...search },
            agent_id: history.agent_id, agent_label: history.agent_label,
        };
    }
}
