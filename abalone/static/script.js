import { BrowserGameSession } from './session.js';

const BLACK = 1, WHITE = 2, EMPTY = 0;
const ROWS = 'abcdefghi';
const DIRECTIONS = [[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [-1, -1]];
const CONTROLLER_HUMAN = 'human';
const CONTROLLER_AI = 'ai';
const session = new BrowserGameSession();
document.addEventListener('visibilitychange', () => {
    if (document.hidden) session.cancelPonder();
    else if (gameStarted && !state?.paused && !agentMoveInFlight) fetchState();
});

/* Build set of valid positions */
const VALID = [];
for (let r = 0; r < 9; r++) {
    const cmin = r <= 4 ? 1 : r - 3;
    const cmax = r <= 4 ? 5 + r : 9;
    for (let c = cmin; c <= cmax; c++) VALID.push([r, c]);
}

/* ── Hex geometry ──────────────────────────────────────── */
const R = 31;                // marble radius
const H_SP = R * 2.2;          // horizontal cell spacing
const V_SP = R * 1.9;          // vertical row spacing
const CX = 385;              // SVG center x
const CY = 325;              // SVG center y

function hexPx(r, c) {
    return {
        x: CX + H_SP * (c - r / 2 - 3),
        y: CY - V_SP * (r - 4),
    };
}

function posKey(r, c) { return ROWS[r] + c; }
function parsePos(s) { return [ROWS.indexOf(s[0]), parseInt(s[1])]; }
function getController(player) {
    return state?.controllers?.[String(player)] || CONTROLLER_HUMAN;
}
function getAgentMeta(agentId) {
    return (state?.available_agents || []).find(agent => agent.id === agentId) || null;
}
function getSelectedAgentId(player) {
    return player === BLACK ? state?.black_ai_id : state?.white_ai_id;
}
function controllerLabel(player) {
    if (getController(player) !== CONTROLLER_AI) return 'Human';
    const meta = getAgentMeta(getSelectedAgentId(player));
    return meta ? `AI: ${meta.label}` : 'AI';
}

/* ── State ─────────────────────────────────────────────── */
let state = null;
let selected = [];
let stateFetchedAt = 0;
let fetchInFlight = false;
let agentMoveInFlight = false;
let nextAgentTurnTimer = null;
let gameStarted = false;
let hasPlayedGame = false;
let wasPausedBeforeModal = false;
let gameOverDismissed = false;
let lastHistoryKey = '';
let configModalDirty = false;
let configDepthAuto = { [BLACK]: true, [WHITE]: true };
let engineError = null;
let engineReady = false;

function markConfigModalDirty() {
    configModalDirty = true;
}

function updateEngineStatus() {
    const pill = document.getElementById('engine-status');
    const text = document.getElementById('engine-status-text');
    if (!pill || !text) return;

    pill.className = 'engine-pill';
    if (engineError) {
        pill.classList.add('error');
        pill.title = engineError;
        text.textContent = 'Engine Error';
        return;
    }
    if (!engineReady || !state?.engine?.ready) {
        pill.classList.add('loading');
        pill.title = 'Initializing WebAssembly search engine';
        text.textContent = 'Loading Wasm…';
        return;
    }
    if (agentMoveInFlight) {
        const modeTag = state.engine.threaded ? 'MT' : 'ST';
        pill.classList.add('thinking');
        pill.title = `WebAssembly engine (${modeTag}) is searching`;
        text.textContent = `AI Thinking… (${modeTag})`;
        return;
    }
    if (session.pondering) {
        pill.classList.add('thinking');
        pill.title = 'The AI is considering likely replies on one background worker.';
        text.textContent = 'AI pondering…';
        return;
    }
    if (state.engine.threaded) {
        pill.classList.add('ready-mt');
        pill.title = 'Multi-threaded WebAssembly search engine active (SharedArrayBuffer)';
        text.textContent = 'Wasm · Multi-thread';
    } else {
        pill.classList.add('ready-st');
        pill.title = state.engine.fallbackReason
            ? `Single-threaded WebAssembly fallback (${state.engine.fallbackReason})`
            : 'Single-threaded WebAssembly search engine active';
        text.textContent = 'Wasm · Single-thread';
    }
}

/* ── Session / Engine Bridge ───────────────────────────── */
async function ensureSessionReady() {
    if (engineReady) return;
    await session.init();
    engineReady = true;
    engineError = null;
}

async function fetchState(force = false) {
    if (fetchInFlight && !force) return;
    fetchInFlight = true;
    try {
        await ensureSessionReady();
        state = await session.getState();
        stateFetchedAt = Date.now();
        render();
        if (isConfigModalOpen()) hydrateConfigModalFromState();
        maybeAutoAgentTurn();
    } catch (err) {
        engineError = err?.message || String(err);
        updateEngineStatus();
    } finally {
        fetchInFlight = false;
    }
}
async function doMove(m) {
    await ensureSessionReady();
    const d = await session.applyHumanMove(m);
    if (d.error) { await fetchState(true); return; }
    selected = [];
    await fetchState(true);
}
async function doUndo() {
    await ensureSessionReady();
    await session.undo();
    selected = [];
    await fetchState(true);
}
async function doReset() {
    await ensureSessionReady();
    document.getElementById('game-over').classList.remove('show');
    closeGameConfigModal();
    await session.reset();
    selected = [];
    await fetchState(true);
}
async function doPause() {
    await ensureSessionReady();
    await session.togglePause();
    await fetchState(true);
}

function scheduleAutoAgentTurn() {
    if (nextAgentTurnTimer !== null) return;
    nextAgentTurnTimer = setTimeout(() => {
        nextAgentTurnTimer = null;
        maybeAutoAgentTurn();
    }, 0);
}

function maybeAutoAgentTurn() {
    if (!engineReady || !gameStarted) return;
    if (!state) return;
    if (state.game_over || state.paused) return;
    if (state.current_controller !== CONTROLLER_AI) return;
    if (agentMoveInFlight) return;
    agentMoveInFlight = true;
    updateEngineStatus();
    session.applyAgentMove()
        .then(() => {
            selected = [];
            return fetchState(true);
        })
        .finally(() => {
            agentMoveInFlight = false;
            updateEngineStatus();
            scheduleAutoAgentTurn();
        });
}

/* ── Game Config Modal ─────────────────────────────────── */
function setConfigValue(id, value) {
    const el = document.getElementById(id);
    if (!el || value == null) return;
    el.value = String(value);
}
function getConfigAgentSelectId(player) {
    return player === BLACK ? 'cfg-black-ai' : 'cfg-white-ai';
}
function getConfigDepthInputId(player) {
    return player === BLACK ? 'cfg-black-ai-depth' : 'cfg-white-ai-depth';
}
function getConfigSelectedAgentId(player) {
    const el = document.getElementById(getConfigAgentSelectId(player));
    return el?.value || getSelectedAgentId(player) || '';
}
function getConfigDepthInput(player) {
    return document.getElementById(getConfigDepthInputId(player));
}
function getAgentDefaultDepth(agentId) {
    const meta = getAgentMeta(agentId);
    const defaultDepth = Number(meta?.default_depth);
    return Number.isFinite(defaultDepth) && defaultDepth >= 0 ? Math.trunc(defaultDepth) : 0;
}
function sanitizeDepthValue(value) {
    if (value == null) return '';
    const raw = String(value).trim();
    if (!raw) return '';
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) return '';
    return String(Math.max(0, Math.trunc(parsed)));
}
function setConfigDepthValue(player, value, auto = false) {
    const input = getConfigDepthInput(player);
    if (!input) return;
    input.value = sanitizeDepthValue(value);
    configDepthAuto[player] = auto;
}
function syncDepthInputToAgentDefault(player, force = false) {
    if (!force && !configDepthAuto[player]) return;
    setConfigDepthValue(player, getAgentDefaultDepth(getConfigSelectedAgentId(player)), true);
}
function normalizeConfigDepthInput(player, markManual = false) {
    const input = getConfigDepthInput(player);
    if (!input) return 0;

    const sanitized = sanitizeDepthValue(input.value);
    if (!sanitized) {
        syncDepthInputToAgentDefault(player, true);
        return Number(getConfigDepthInput(player)?.value || 0);
    }

    input.value = sanitized;
    if (markManual) configDepthAuto[player] = false;
    return Number(sanitized);
}
function populateAgentSelectors(preferredValues = {}) {
    const selects = [
        { id: 'cfg-black-ai', value: preferredValues.black_ai_id ?? state?.black_ai_id },
        { id: 'cfg-white-ai', value: preferredValues.white_ai_id ?? state?.white_ai_id },
    ];
    const agents = state?.available_agents || [];
    for (const cfg of selects) {
        const el = document.getElementById(cfg.id);
        if (!el) continue;
        const current = cfg.value || el.value;
        el.replaceChildren(...agents.map(agent => {
            const named = agent.label === agent.owner || agent.label.startsWith(`${agent.owner}:`);
            return new Option(named ? agent.label : `${agent.label} (${agent.owner})`, agent.id);
        }));
        if (current) el.value = current;
    }
}
function hydrateConfigModalFromState(force = false) {
    if (!state) return;
    if (!isConfigModalOpen()) return;
    if (configModalDirty && !force) return;

    const mode = state.mode || 'hvh';
    const humanColor = state.human_side === WHITE ? 'white' : 'black';
    const modeEl = document.querySelector(`input[name="cfg-mode"][value="${mode}"]`);
    const colorEl = document.querySelector(`input[name="cfg-color"][value="${humanColor}"]`);
    if (modeEl) modeEl.checked = true;
    if (colorEl) colorEl.checked = true;

    setConfigValue('cfg-layout', state.board_layout || 'standard');
    document.getElementById('cfg-ponder').checked = state.ponder;
    setConfigValue('cfg-game-time', Math.floor((state.game_time_ms || 0) / 60000));
    setConfigValue('cfg-max-moves', state.max_moves ?? 500);
    setConfigValue('cfg-p1-move-limit', state.player1_time_per_turn_s ?? 30);
    setConfigValue('cfg-p2-move-limit', state.player2_time_per_turn_s ?? 30);

    populateAgentSelectors({
        black_ai_id: state.black_ai_id,
        white_ai_id: state.white_ai_id,
    });
    setConfigDepthValue(BLACK, state.black_ai_depth, false);
    setConfigDepthValue(WHITE, state.white_ai_depth, false);
    if (state.black_ai_depth == null) syncDepthInputToAgentDefault(BLACK, true);
    if (state.white_ai_depth == null) syncDepthInputToAgentDefault(WHITE, true);
    syncConfigSections();
}
function syncConfigSections() {
    const modeEl = document.querySelector('input[name="cfg-mode"]:checked');
    const humanColorSection = document.getElementById('cfg-human-color-section');
    const blackAiSection = document.getElementById('cfg-black-ai-section');
    const whiteAiSection = document.getElementById('cfg-white-ai-section');
    if (!modeEl || !humanColorSection || !blackAiSection || !whiteAiSection) return;

    const mode = modeEl.value;
    const colorVal = document.querySelector('input[name="cfg-color"]:checked')?.value || 'black';
    const humanSide = colorVal === 'black' ? BLACK : WHITE;

    humanColorSection.style.display = mode === 'hva' ? '' : 'none';
    blackAiSection.style.display = mode === 'ava' || (mode === 'hva' && humanSide !== BLACK) ? '' : 'none';
    whiteAiSection.style.display = mode === 'ava' || (mode === 'hva' && humanSide !== WHITE) ? '' : 'none';
}
function onConfigAgentChange(player) {
    syncDepthInputToAgentDefault(player);
    markConfigModalDirty();
    syncConfigSections();
}
function onConfigDepthInput(player) {
    const input = getConfigDepthInput(player);
    if (!input) return;

    if (input.value.trim() === '') {
        configDepthAuto[player] = true;
        markConfigModalDirty();
        return;
    }

    input.value = sanitizeDepthValue(input.value);
    configDepthAuto[player] = false;
    markConfigModalDirty();
}
function onConfigDepthBlur(player) {
    normalizeConfigDepthInput(player);
}
function isConfigModalOpen() {
    return document.getElementById('game-config-modal').classList.contains('show');
}
async function openGameConfigModal() {
    const closeBtn = document.getElementById('config-close-btn');
    // Show × only if a game has already been played (not first visit)
    closeBtn.style.display = hasPlayedGame ? 'block' : 'none';
    // Auto-pause the running game
    if (gameStarted && state && !state.paused && !state.game_over) {
        wasPausedBeforeModal = false;
        await ensureSessionReady();
        await session.togglePause();
        await fetchState(true);
    } else {
        wasPausedBeforeModal = state?.paused || false;
    }
    gameStarted = false;
    document.getElementById('game-config-modal').classList.add('show');
    configModalDirty = false;
    hydrateConfigModalFromState(true);
}
async function closeGameConfigModal() {
    document.getElementById('game-config-modal').classList.remove('show');
    configModalDirty = false;
    gameStarted = hasPlayedGame;
    // Resume if we auto-paused (and user didn't manually pause before)
    if (hasPlayedGame && !wasPausedBeforeModal && state?.paused && !state?.game_over) {
        await ensureSessionReady();
        await session.togglePause();
        await fetchState(true);
    } else {
        scheduleAutoAgentTurn();
    }
}

function isHowToModalOpen() {
    return document.getElementById('how-to-play-modal').classList.contains('show');
}
function openHowToPlayModal() {
    document.getElementById('how-to-play-modal').classList.add('show');
}
function closeHowToPlayModal() {
    document.getElementById('how-to-play-modal').classList.remove('show');
}

async function startGame() {
    const mode = document.querySelector('input[name="cfg-mode"]:checked').value;
    const colorVal = document.querySelector('input[name="cfg-color"]:checked').value;
    const human_side = colorVal === 'black' ? 'black' : 'white';
    const board_layout = document.getElementById('cfg-layout').value;
    const black_ai_id = document.getElementById('cfg-black-ai').value;
    const white_ai_id = document.getElementById('cfg-white-ai').value;
    const black_ai_depth = normalizeConfigDepthInput(BLACK);
    const white_ai_depth = normalizeConfigDepthInput(WHITE);
    const gameTimeMin = Number(document.getElementById('cfg-game-time').value) || 0;
    const max_moves = Number(document.getElementById('cfg-max-moves').value) || 0;
    const player1_time_per_turn_s = Number(document.getElementById('cfg-p1-move-limit').value) || 0;
    const player2_time_per_turn_s = Number(document.getElementById('cfg-p2-move-limit').value) || 0;

    const payload = {
        mode,
        human_side,
        ponder: document.getElementById('cfg-ponder').checked,
        board_layout,
        black_ai_id,
        black_ai_depth,
        white_ai_id,
        white_ai_depth,
        game_time_ms: gameTimeMin * 60 * 1000,
        max_moves,
        player1_time_per_turn_s,
        player2_time_per_turn_s,
    };

    await ensureSessionReady();
    const cfgRes = await session.configure(payload);
    if (cfgRes?.error) {
        engineError = cfgRes.error;
        updateEngineStatus();
        return;
    }
    await session.reset();
    selected = [];
    document.getElementById('game-over').classList.remove('show');
    gameStarted = true;
    hasPlayedGame = true;
    gameOverDismissed = false;
    wasPausedBeforeModal = true;  // skip resume logic — reset already unpaused
    configModalDirty = false;
    closeGameConfigModal();
    await fetchState(true);
}



/* ── Resign ────────────────────────────────────────────── */
async function doResign() {
    if (!state || state.game_over) return;
    await ensureSessionReady();
    await session.resign();
    await fetchState(true);
}

/* ── Game Over ─────────────────────────────────────────── */
function closeGameOver() {
    document.getElementById('game-over').classList.remove('show');
    gameOverDismissed = true;
}

/* ── Selection ─────────────────────────────────────────── */
function toggleSelect(ps) {
    if (!gameStarted || isConfigModalOpen() || isHowToModalOpen()) return;
    if (state.game_over) return;
    if (state.paused) return;
    if (state.current_controller !== CONTROLLER_HUMAN) return;
    const val = state.cells[ps];

    /* Clicked opponent or empty → try as destination */
    if (val !== state.current_player) {
        const dests = getValidDestinations();
        if (dests[ps]) { doMove(dests[ps]); }
        else { selected = []; render(); }
        return;
    }

    /* Toggle own marble */
    const idx = selected.indexOf(ps);
    if (idx >= 0) {
        selected.splice(idx, 1);
        render();
        return;
    }

    /* If already 3 selected, start a new selection with this marble */
    if (selected.length >= 3) {
        selected = [ps];
        render();
        return;
    }

    /* If user clicks a non-adjacent marble, clear selection and start new */
    if (selected.length > 0 && !isAdjacentToAny(ps, selected)) {
        selected = [ps];
        render();
        return;
    }
    /* Otherwise, try adding it */
    selected.push(ps);

    /* Keep your existing line constraint */
    if (selected.length > 1 && !isLine(selected)) {
        // If it breaks line, revert to a fresh selection on the clicked marble
        selected = [ps];
    }

    render();
    }

function isLine(sel) {
    if (sel.length <= 1) return true;
    const pts = sel.map(parsePos).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const d = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]];
    if (!DIRECTIONS.some(dd => dd[0] === d[0] && dd[1] === d[1])) return false;
    for (let i = 2; i < pts.length; i++) {
        if (pts[i][0] !== pts[0][0] + i * d[0] || pts[i][1] !== pts[0][1] + i * d[1]) return false;
    }
    return true;
}

function areAdjacent(a, b) {
    const [ar, ac] = parsePos(a);
    const [br, bc] = parsePos(b);
    const dr = br - ar;
    const dc = bc - ac;
    return DIRECTIONS.some(([rr, cc]) => rr === dr && cc === dc);
}

function isAdjacentToAny(ps, sel) {
    return sel.some(s => areAdjacent(ps, s));
}

/*
 * Exclude ambiguous destination tiles.
 * If multiple legal moves map to the same destination tile, that tile is
 * removed because the destination alone does not uniquely determine the
 * intended move.
 */
/* ── Destination map ───────────────────────────────────── */
function getValidDestinations() {
    if (!selected.length || !state) return {};

    const dests = {};
    const ambiguous = new Set();

    function moveKey(lm) {
        return `${lm.is_inline ? 1 : 0}:${lm.direction[0]},${lm.direction[1]}:${lm.marbles.join(',')}`;
    }

    function addDest(d, lm) {
        if (ambiguous.has(d)) return;

        if (!(d in dests)) {
            dests[d] = lm;
            return;
        }

        // A different move maps to the same destination tile => ambiguous, disable it
        if (moveKey(dests[d]) !== moveKey(lm)) {
            delete dests[d];
            ambiguous.add(d);
        }
    }

    for (const lm of state.legal_moves) {
        const mset = new Set(lm.marbles);
        if (mset.size !== selected.length) continue;
        if (!selected.every(s => mset.has(s))) continue;

        const [dr, dc] = lm.direction;

        /* Broadside: destination cells that are NOT already in the group */
        const destCells = lm.marbles.map(m => {
            const [r, c] = parsePos(m);
            return posKey(r + dr, c + dc);
        });

        for (const d of destCells) {
            if (!mset.has(d)) addDest(d, lm);
        }

        /* Inline: also mark the goal cell (where leading marble ends up) */
        if (lm.is_inline) {
            let best = lm.marbles[0], bestDot = -Infinity;
            for (const m of lm.marbles) {
                const [r, c] = parsePos(m);
                const dot = r * dr + c * dc;
                if (dot > bestDot) { bestDot = dot; best = m; }
            }
            const [lr, lc] = parsePos(best);
            addDest(posKey(lr + dr, lc + dc), lm);
        }
    }

    return dests;
}

/* ── Render ────────────────────────────────────────────── */
function render() {
    if (!state) return;
    updateEngineStatus();
    renderGameTimer();
    renderMoveTimers();
    renderScore();
    renderControllers();
    renderTurn();
    renderEndBanner();
    renderPause();
    renderBoard();
    renderHistory();
    if (state.game_over && !gameOverDismissed) showGameOver();
}

function winnerPlayer() {
    if (state.winner === BLACK || state.winner === WHITE) return state.winner;
    return state.score['1'] >= 6 ? BLACK : WHITE;
}

function gameOverText() {
    const reason = state.game_over_reason;

    if (reason === 'resign') {
        const winner = winnerPlayer();
        const winnerName = winner === BLACK ? 'Black' : 'White';
        const loserName = winner === BLACK ? 'White' : 'Black';
        return {
            title: `${winnerName} Wins!`,
            reason: `${loserName} resigned.`,
            banner: `${winnerName} wins: ${loserName} resigned.`,
            cls: 'resign',
        };
    }

    if (reason === 'max_moves') {
        if (state.winner == null) {
            return {
                title: 'Draw!',
                reason: `Max moves reached. Score and total time used tied.`,
                banner: `Draw: max moves reached with tied score and tied total time.`,
                cls: 'max_moves',
            };
        }
        const winner = winnerPlayer();
        const winnerName = winner === BLACK ? 'Black' : 'White';
        if (state.winner_tiebreak === 'least_total_time') {
            return {
                title: `${winnerName} Wins!`,
                reason: `Max moves reached. Score tied, so ${winnerName} won on total time used.`,
                banner: `${winnerName} wins on total-time tiebreak after max moves.`,
                cls: 'max_moves',
            };
        }
        return {
            title: `${winnerName} Wins!`,
            reason: `Max moves reached. ${winnerName} captured more.`,
            banner: `${winnerName} wins: max moves reached.`,
            cls: 'max_moves',
        };
    }

    if (reason === 'timeout') {
        if (state.winner == null) {
            return {
                title: 'Draw!',
                reason: `Game time expired. Score and total time used tied.`,
                banner: `Draw: game time expired with tied score and tied total time.`,
                cls: 'timeout',
            };
        }
        const winner = winnerPlayer();
        const winnerName = winner === BLACK ? 'Black' : 'White';
        if (state.winner_tiebreak === 'least_total_time') {
            return {
                title: `${winnerName} Wins!`,
                reason: `Game time expired. Score tied, so ${winnerName} won on total time used.`,
                banner: `${winnerName} wins on total-time tiebreak after timeout.`,
                cls: 'timeout',
            };
        }
        return {
            title: `${winnerName} Wins!`,
            reason: `Game time expired. ${winnerName} captured more.`,
            banner: `${winnerName} wins: game time expired.`,
            cls: 'timeout',
        };
    }

    // Default: score
    const winner = winnerPlayer();
    const winnerName = winner === BLACK ? 'Black' : 'White';
    return {
        title: `${winnerName} Wins!`,
        reason: `${winnerName} pushed 6 marbles off the board.`,
        banner: `${winnerName} wins by capture.`,
        cls: 'score',
    };
}

function getClockMs(player) {
    const key = String(player);
    let ms = state.time_left_ms?.[key] ?? 0;
    if (gameStarted && !state.game_over && !state.paused && state.current_player === player) {
        ms -= (Date.now() - stateFetchedAt);
    }
    return Math.max(0, ms);
}

function getTotalClockMs() {
    const blackMs = state.time_left_ms?.[String(BLACK)] ?? 0;
    const whiteMs = state.time_left_ms?.[String(WHITE)] ?? 0;
    let totalMs = blackMs + whiteMs;
    if (gameStarted && !state.game_over && !state.paused) {
        totalMs -= (Date.now() - stateFetchedAt);
    }
    return Math.max(0, totalMs);
}

function formatClock(ms) {
    if (ms <= 0) return '00:00';
    const total = Math.ceil(ms / 1000);
    const mins = Math.floor(total / 60);
    const secs = total % 60;
    return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function getTimeUsedLabel(player) {
    const key = String(player);
    return formatClock(state?.time_used_ms?.[key] ?? 0);
}

function formatPreciseDuration(ms) {
    if (ms == null || ms <= 0) return '0.000s';
    const totalMs = Math.round(ms);
    const mins = Math.floor(totalMs / 60000);
    const secs = Math.floor((totalMs % 60000) / 1000);
    const millis = totalMs % 1000;
    if (mins > 0) {
        return `${mins}:${String(secs).padStart(2, '0')}.${String(millis).padStart(3, '0')}`;
    }
    return `${secs}.${String(millis).padStart(3, '0')}s`;
}

function getPreciseTimeUsedLabel(player) {
    const key = String(player);
    return formatPreciseDuration(state?.time_used_ms?.[key] ?? 0);
}

function renderGameTimer() {
    const el = document.getElementById('game-timer');
    if (!el) return;
    el.textContent = formatClock(getTotalClockMs());
}

function getMoveTimeLeftMs() {
    if (!state || !gameStarted || state.game_over || state.paused) return null;

    // Use per-player turn time limit
    const turnLimitS = state.current_player === BLACK
        ? state.player1_time_per_turn_s
        : state.player2_time_per_turn_s;

    if (!turnLimitS || turnLimitS <= 0) return null;
    const limitMs = turnLimitS * 1000;
    const elapsed = Date.now() - stateFetchedAt + (stateFetchedAt - state.turn_start_ms);
    return Math.max(0, limitMs - elapsed);
}

function renderMoveTimers() {
    const p1El = document.getElementById('p1-move-timer');
    const p2El = document.getElementById('p2-move-timer');
    const moveMs = getMoveTimeLeftMs();

    if (moveMs == null) {
        p1El.textContent = '';
        p2El.textContent = '';
        return;
    }

    const secs = Math.ceil(moveMs / 1000);
    const text = `${secs}s`;
    const warn = secs <= 5;

    if (state.current_player === WHITE) {
        p1El.textContent = text;
        p1El.style.color = warn ? '#e87' : '';
        p2El.textContent = '';
        p2El.style.color = '';
    } else {
        p2El.textContent = text;
        p2El.style.color = warn ? '#e87' : '';
        p1El.textContent = '';
        p1El.style.color = '';
    }
}

function renderScore() {
    document.getElementById('p1-score').textContent = state.score['2'];
    document.getElementById('p2-score').textContent = state.score['1'];

    let blackMoves = 0;
    let whiteMoves = 0;
    for (const entry of state.history) {
        if (entry.player === BLACK) blackMoves += 1;
        if (entry.player === WHITE) whiteMoves += 1;
    }
    document.getElementById('p1-moves-made').textContent = String(whiteMoves);
    document.getElementById('p2-moves-made').textContent = String(blackMoves);

    const totalMoves = state.history.length;
    const maxMoves = Number(state.max_moves || 0);
    const maxLabel = maxMoves > 0 ? String(maxMoves) : '∞';
    document.getElementById('move-count').textContent = `${totalMoves}/${maxLabel}`;
}

function renderControllers() {
    document.getElementById('p1-controller').textContent = controllerLabel(WHITE);
    document.getElementById('p2-controller').textContent = controllerLabel(BLACK);
}

function renderTurn() {
    const p1 = document.getElementById('player1-card');
    const p2 = document.getElementById('player2-card');
    if (state.game_over) {
        p1.classList.remove('active');
        p2.classList.remove('active');
        return;
    }
    if (state.current_player === WHITE) {
        p1.classList.add('active');
        p2.classList.remove('active');
    } else {
        p1.classList.remove('active');
        p2.classList.add('active');
    }
}

function renderPause() {
    const btn = document.getElementById('pause-btn');
    const label = document.getElementById('pause-label');
    const overlay = document.getElementById('pause-overlay');
    if (state.paused) {
        btn.classList.add('active-pause');
        label.textContent = 'Resume';
        overlay.classList.add('show');
    } else {
        btn.classList.remove('active-pause');
        label.textContent = 'Pause';
        overlay.classList.remove('show');
    }
}

function renderEndBanner() {
    const el = document.getElementById('end-banner');
    if (!state.game_over) {
        el.className = '';
        el.textContent = '';
        return;
    }
    const msg = gameOverText();
    const blackTimeUsed = getPreciseTimeUsedLabel(BLACK);
    const whiteTimeUsed = getPreciseTimeUsedLabel(WHITE);
    el.className = `show ${msg.cls}`;
    el.textContent = `${msg.banner} Time used: Black ${blackTimeUsed}, White ${whiteTimeUsed}`;
}

function getLastMovedSet() {
    if (!state || !Array.isArray(state.last_move_marbles)) return new Set();
    return new Set(state.last_move_marbles);
}
function getLastMoveDirection() {
    if (!state || !Array.isArray(state.last_move_direction) || state.last_move_direction.length !== 2) return null;
    return state.last_move_direction;
}
function directionToAngle(direction) {
    const [dr, dc] = direction;
    const dx = H_SP * (dc - dr / 2);
    const dy = -V_SP * dr;
    return Math.atan2(dy, dx) * (180 / Math.PI);
}

/* ── Board SVG ─────────────────────────────────────────── */
function renderBoard() {
    const svg = document.getElementById('board');
    const dests = getValidDestinations();
    const lastMoved = getLastMovedSet();
    const lastMoveDirection = getLastMoveDirection();
    let h = '';

    /* ── Defs: shared gradients ── */
    h += `<defs>
    <radialGradient id="gBlack" cx="38%" cy="32%" r="55%">
      <stop offset="0%" stop-color="#606060"/>
      <stop offset="100%" stop-color="#0a0a0a"/>
    </radialGradient>
    <radialGradient id="gWhite" cx="38%" cy="32%" r="55%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#9999a0"/>
    </radialGradient>
    <radialGradient id="gPit" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#1e3040"/>
      <stop offset="100%" stop-color="#162230"/>
    </radialGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="1" stdDeviation="2" flood-color="#000" flood-opacity=".5"/>
    </filter>
  </defs>`;

    /* ── Board background hex ── */
    h += boardHex();

    /* ── Cells ── */
    for (const [r, c] of VALID) {
        const ps = posKey(r, c);
        const { x, y } = hexPx(r, c);
        const val = state.cells[ps] ?? EMPTY;
        const sel = selected.includes(ps);
        const dst = ps in dests;
        h += cell(x, y, r, c, ps, val, sel, dst, lastMoved.has(ps), lastMoveDirection);
    }

    /* ── Edge labels: row letters on both sides ── */
    for (let r = 0; r < 9; r++) {
        const cmin = r <= 4 ? 1 : r - 3;
        const cmax = r <= 4 ? 5 + r : 9;
        const letter = ROWS[r].toUpperCase();
        const left = hexPx(r, cmin);
        const right = hexPx(r, cmax);
        h += `<text x="${left.x - R - 16}" y="${left.y + 5}" text-anchor="middle"
      font-size="18" fill="#5a8a9e" font-weight="700" font-family="monospace">${letter}</text>`;
        h += `<text x="${right.x + R + 16}" y="${right.y + 5}" text-anchor="middle"
      font-size="18" fill="#5a8a9e" font-weight="700" font-family="monospace">${letter}</text>`;
    }

    /* ── Column numbers along bottom-left diagonal (row a) ── */
    for (let c = 1; c <= 5; c++) {
        const { x, y } = hexPx(0, c);
        h += `<text x="${x}" y="${y + R + 18}" text-anchor="middle"
      font-size="17" fill="#5a8a9e" font-weight="700" font-family="monospace">${c}</text>`;
    }
    /* ── Column numbers along top-right diagonal (row i) ── */
    for (let c = 5; c <= 9; c++) {
        const { x, y } = hexPx(8, c);
        h += `<text x="${x}" y="${y - R - 10}" text-anchor="middle"
      font-size="17" fill="#5a8a9e" font-weight="700" font-family="monospace">${c}</text>`;
    }

    svg.innerHTML = h;
}

function boardHex() {
    const pad = R + 12;
    const corners = [
        hexPx(8, 5),  // i5
        hexPx(8, 9),  // i9
        hexPx(4, 9),  // e9
        hexPx(0, 5),  // a5
        hexPx(0, 1),  // a1
        hexPx(4, 1),  // e1
    ];
    const pts = corners.map(c => {
        const dx = c.x - CX, dy = c.y - CY;
        const len = Math.hypot(dx, dy);
        return [c.x + dx / len * pad, c.y + dy / len * pad];
    });
    let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
    for (let i = 1; i < 6; i++) d += `L${pts[i][0].toFixed(1)},${pts[i][1].toFixed(1)}`;
    d += 'Z';
    return `<path d="${d}" fill="#1a2d3d" stroke="#2a4050" stroke-width="2.5"/>`;
}

function cell(x, y, r, c, ps, val, sel, dst, lastMoved, lastMoveDirection) {
    let h = '';
    const click = `onclick="toggleSelect('${ps}')"`;

    /* Pit (indentation) */
    h += `<circle cx="${x}" cy="${y}" r="${R}" fill="url(#gPit)"
    stroke="#1a2a36" stroke-width="1" ${click} style="cursor:pointer"/>`;

    if (val === BLACK || val === WHITE) {
        const grad = val === BLACK ? 'url(#gBlack)' : 'url(#gWhite)';
        const strokeNorm = val === BLACK ? '#000' : '#888';
        const stroke = sel ? '#4fc3f7' : (lastMoved ? '#3a7c4c' : strokeNorm);
        const strokeWidth = sel ? 3 : (lastMoved ? 2.2 : 1.2);
        h += `<circle cx="${x}" cy="${y}" r="${R - 3}" fill="${grad}"
      stroke="${stroke}" stroke-width="${strokeWidth}"
      filter="url(#shadow)" ${click} style="cursor:pointer"/>`;
        if (lastMoved) {
            h += `<circle cx="${x}" cy="${y}" r="${R + 2.5}" fill="none"
        stroke="#6EC886FF" stroke-width="1.8" opacity=".55" style="pointer-events:none"/>`;
            if (lastMoveDirection) {
                h += movedDirectionMarker(x, y, lastMoveDirection);
            }
        }
        if (sel) {
            h += `<circle cx="${x}" cy="${y}" r="${R + 1}" fill="none"
        stroke="#4fc3f7" stroke-width="2" opacity=".55" style="pointer-events:none"/>`;
        }
    } else {
        /* Empty — show coordinate */
        h += `<text x="${x}" y="${y + 4}" text-anchor="middle"
      font-size="15" fill="#3e6070" font-family="monospace" font-weight="600"
      ${click} style="cursor:pointer;pointer-events:all">${ps}</text>`;
    }

    /* Destination glow */
    if (dst) {
        h += `<circle cx="${x}" cy="${y}" r="${R - 1}" fill="#4fc3f7" opacity=".18"
      stroke="#4fc3f7" stroke-width="2.5" stroke-dasharray="${val !== EMPTY ? '0' : '4 3'}"
      ${click} style="cursor:pointer"/>`;
        h += `<circle cx="${x}" cy="${y}" r="5" fill="#4fc3f7" opacity=".9"
      ${click} style="cursor:pointer"/>`;
    }

    return h;
}

function movedDirectionMarker(x, y, direction) {
    const angle = directionToAngle(direction);
    const rad = angle * (Math.PI / 180);
    const offset = R - 11;
    const tx = x + Math.cos(rad) * offset;
    const ty = y + Math.sin(rad) * offset;
    return `<g transform="translate(${tx.toFixed(2)} ${ty.toFixed(2)}) rotate(${angle.toFixed(2)})">
      <path d="M0,-6 L10,0 L0,6" fill="none" stroke="#7BF1A8" stroke-width="4.2"
      stroke-linecap="round" stroke-linejoin="round" opacity=".98" style="pointer-events:none"/>
    </g>`;
}

/* ── History ───────────────────────────────────────────── */
function formatDuration(ms) {
    return formatPreciseDuration(ms);
}

function renderHistory() {
    const el = document.getElementById('history-list');

    const last = state.history.at(-1);
    const key = [state.history.length, last?.notation, last?.agent_id, last?.duration_ms,
        last?.search?.completed_depth, last?.search?.decision_source].join(':');
    if (key === lastHistoryKey) return;
    const prevLen = parseInt(lastHistoryKey) || 0;
    lastHistoryKey = key;

    if (!state.history.length) {
        el.innerHTML = '';
        return;
    }
    let h = '';
    for (let i = 0; i < state.history.length; i++) {
        const e = state.history[i];
        const sym = e.player === BLACK ? '●' : '○';
        const symColor = e.player === BLACK ? '#555' : '#eee';
        const src = e.source === CONTROLLER_AI ? 'AI' : 'H';
        const method = { opening_book: 'Book', ponder: 'Pondered' }[e.search?.decision_source];
        const depth = e.search?.completed_depth > 0
            ? `${method ? method + ' · ' : ''}Depth ${e.search.completed_depth}` : '';
        const agentLabel = e.source === CONTROLLER_AI && e.agent_label
            ? `<div class="history-agent"><span title="${e.agent_label}">${e.agent_label}</span>
                <span>${depth}</span></div>` : '';
        const dur = formatDuration(e.duration_ms);
        h += `<div class="history-entry">
      <span class="history-num">${i + 1}.</span>
      <span class="history-player" style="color:${symColor}">${sym}</span>
      <span class="history-source">${src}</span>
      <span class="history-move">${e.notation}</span>
      ${e.pushoff ? '<span class="history-push">dislodged!</span>' : ''}
      <span class="history-time">${dur}</span>
      ${agentLabel}
    </div>`;
    }
    el.innerHTML = h;
    if (state.history.length > prevLen) {
        el.scrollTop = el.scrollHeight;
    }
}

/* ── Game over ─────────────────────────────────────────── */
function showGameOverLegacy() {
    const msg = gameOverText();
    document.getElementById('go-title').textContent = msg.title;
    document.getElementById('go-reason').textContent = msg.reason;
    document.getElementById('go-sub').textContent =
        `Score: ${state.score['1']} – ${state.score['2']} | ` +
        `Time used: Black ${getTimeUsedLabel(BLACK)}, White ${getTimeUsedLabel(WHITE)}`;
    document.getElementById('game-over').classList.add('show');
}

/* ── Init ──────────────────────────────────────────────── */
function showGameOver() {
    const msg = gameOverText();
    const blackTimeUsed = getPreciseTimeUsedLabel(BLACK);
    const whiteTimeUsed = getPreciseTimeUsedLabel(WHITE);
    document.getElementById('go-title').textContent = msg.title;
    document.getElementById('go-reason').textContent = msg.reason;
    document.getElementById('go-sub').textContent =
        `Score: ${state.score['1']} - ${state.score['2']} | ` +
        `Time used: Black ${blackTimeUsed}, White ${whiteTimeUsed}`;
    document.getElementById('game-over').classList.add('show');
}

Object.assign(window, {
    toggleSelect,
    openGameConfigModal,
    closeGameConfigModal,
    openHowToPlayModal,
    closeHowToPlayModal,
    startGame,
    doPause,
    doResign,
    doUndo,
    doReset,
    closeGameOver,
});

updateEngineStatus();
fetchState();
openGameConfigModal();
for (const el of document.querySelectorAll(
    'input[name="cfg-mode"], input[name="cfg-color"], #cfg-ponder, #cfg-layout, #cfg-game-time, #cfg-max-moves, #cfg-p1-move-limit, #cfg-p2-move-limit'
)) {
    el.addEventListener('change', () => {
        markConfigModalDirty();
        syncConfigSections();
    });
    el.addEventListener('input', markConfigModalDirty);
    el.addEventListener('focus', markConfigModalDirty);
}
document.getElementById('cfg-black-ai').addEventListener('change', () => { onConfigAgentChange(BLACK); });
document.getElementById('cfg-white-ai').addEventListener('change', () => { onConfigAgentChange(WHITE); });
document.getElementById('cfg-black-ai').addEventListener('focus', markConfigModalDirty);
document.getElementById('cfg-white-ai').addEventListener('focus', markConfigModalDirty);
document.getElementById('cfg-black-ai-depth').addEventListener('input', () => { onConfigDepthInput(BLACK); });
document.getElementById('cfg-white-ai-depth').addEventListener('input', () => { onConfigDepthInput(WHITE); });
document.getElementById('cfg-black-ai-depth').addEventListener('blur', () => { onConfigDepthBlur(BLACK); });
document.getElementById('cfg-white-ai-depth').addEventListener('blur', () => { onConfigDepthBlur(WHITE); });
document.getElementById('cfg-black-ai-depth').addEventListener('focus', markConfigModalDirty);
document.getElementById('cfg-white-ai-depth').addEventListener('focus', markConfigModalDirty);
document.getElementById('how-to-play-modal').addEventListener('click', (e) => {
    if (e.target.id === 'how-to-play-modal') closeHowToPlayModal();
});
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isHowToModalOpen()) closeHowToPlayModal();
});
setInterval(() => {
    if (!state) return;
    if (state.engine.pondering !== session.pondering) {
        state.engine.pondering = session.pondering;
        updateEngineStatus();
    }
    renderGameTimer();
    renderMoveTimers();
    if (gameStarted && !state.game_over && !state.paused) {
        const moveMs = getMoveTimeLeftMs();
        if (getTotalClockMs() <= 0 || (moveMs != null && moveMs <= 0)) {
            fetchState();
        }
    }
}, 250);
