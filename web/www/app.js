// The demo page: board, controls and game flow. The rules (legal moves, notation, game
// status) come from an engine instance on this thread; searches run in worker.js.
/* global makeEngine */

const LEVELS = {
  casual: { depth: 2, movetime: 5000 },
  club: { depth: 6, movetime: 5000 },
  strong: { depth: 0, movetime: 1000 },
  full: { depth: 0, movetime: 3000 },
};
const GLYPH = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' };
const TEXT = '︎'; // render the glyphs as text, not emoji
const SELF_PLAY_PAUSE_MS = 450;
const SLIDE_MS = 230;
const REDUCED_MOTION = matchMedia('(prefers-reduced-motion: reduce)').matches;

const $ = (id) => document.getElementById(id);
const boardEl = $('board');

let module = null;
let rules = null; // engine instance used for the rules
let worker = null;
let moves = []; // UCI moves from the start position
let sans = []; // the same moves in algebraic notation
let evalHist = [0]; // White's evaluation (centipawns) after each ply
let legal = [];
let pieces = new Array(64).fill(null); // e.g. "wK", or null
let mode = 'w';
let orientation = 'w';
let selected = null;
let drag = null;
let searchId = 0;
let thinking = false;
let selfPlayTimer = null;
let gameOver = null; // { text, pgn, winner } once the game has ended

const sqName = (sq) => 'abcdefgh'[sq % 8] + (Math.floor(sq / 8) + 1);
const sqIndex = (name) => (name.charCodeAt(0) - 97) + (name.charCodeAt(1) - 49) * 8;
const sideToMove = () => (moves.length % 2 === 0 ? 'w' : 'b');
const positionCmd = () => 'startpos' + (moves.length ? ' moves ' + moves.join(' ') : '');
const playersTurn = () => !gameOver && mode !== 'self' && sideToMove() === mode;

// ---------- board geometry ----------

const squares = [];
function buildBoard() {
  boardEl.innerHTML = '';
  for (let i = 0; i < 64; i++) {
    const el = document.createElement('div');
    boardEl.appendChild(el);
    squares.push(el);
  }
}

// Board element i (row-major from the top-left corner) -> square index, and back.
function squareAt(i) {
  const row = Math.floor(i / 8);
  const col = i % 8;
  return orientation === 'w' ? (7 - row) * 8 + col : row * 8 + (7 - col);
}
function cellOf(sq) {
  const rank = Math.floor(sq / 8);
  const file = sq % 8;
  return orientation === 'w' ? { row: 7 - rank, col: file } : { row: rank, col: 7 - file };
}
const elOf = (sq) => {
  const { row, col } = cellOf(sq);
  return squares[row * 8 + col];
};

function readFen(fen) {
  pieces = new Array(64).fill(null);
  const rows = fen.split(' ')[0].split('/');
  rows.forEach((row, r) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) {
        file += Number(ch);
      } else {
        const color = ch === ch.toUpperCase() ? 'w' : 'b';
        pieces[(7 - r) * 8 + file] = color + ch.toUpperCase();
        file++;
      }
    }
  });
}

function pieceEl(piece) {
  const span = document.createElement('span');
  span.className = 'pc ' + piece[0];
  span.textContent = GLYPH[piece[1].toLowerCase()] + TEXT;
  return span;
}

// ---------- drawing ----------

function render() {
  const last = moves.length ? moves[moves.length - 1] : null;
  const lastFrom = last ? sqIndex(last.slice(0, 2)) : -1;
  const lastTo = last ? sqIndex(last.slice(2, 4)) : -1;
  const inCheck = sans.length && /[+#]$/.test(sans[sans.length - 1]);
  const targets = new Set(
    selected === null ? [] : legal.filter((m) => m.startsWith(sqName(selected))).map((m) => sqIndex(m.slice(2, 4)))
  );

  squares.forEach((el, i) => {
    const sq = squareAt(i);
    const piece = pieces[sq];
    const cls = ['sq', (Math.floor(sq / 8) + (sq % 8)) % 2 === 0 ? 'd' : 'l'];
    if (sq === lastFrom || sq === lastTo) cls.push('last');
    if (sq === selected) cls.push('sel');
    if (targets.has(sq)) cls.push('target');
    if (piece) cls.push('occupied');
    if (inCheck && piece === sideToMove() + 'K') cls.push('check');
    el.className = cls.join(' ');
    el.innerHTML = '';
    if (i % 8 === 0) addCoord(el, 'rank', String(Math.floor(sq / 8) + 1));
    if (i >= 56) addCoord(el, 'file', 'abcdefgh'[sq % 8]);
    if (piece) {
      const p = pieceEl(piece);
      if (playersTurn() && piece[0] === mode) p.classList.add('movable');
      if (drag && drag.moved && drag.from === sq) p.classList.add('dragging');
      el.appendChild(p);
    }
  });
  $('evalbar').classList.toggle('flipped', orientation === 'b');
}

function addCoord(el, kind, text) {
  const c = document.createElement('span');
  c.className = 'coord ' + kind;
  c.textContent = text;
  el.appendChild(c);
}

function renderMoves() {
  const list = $('moves');
  list.innerHTML = '';
  for (let i = 0; i < sans.length; i += 2) {
    const li = document.createElement('li');
    li.innerHTML = `<span class="n">${i / 2 + 1}.</span>`;
    for (const j of [i, i + 1]) {
      const span = document.createElement('span');
      span.className = 'm' + (j === sans.length - 1 ? ' cur' : '');
      span.textContent = sans[j] || '';
      li.appendChild(span);
    }
    list.appendChild(li);
  }
  list.scrollTo({ top: list.scrollHeight, behavior: REDUCED_MOTION ? 'auto' : 'smooth' });
  $('movecount').textContent = sans.length ? `${Math.ceil(sans.length / 2)} move${sans.length > 2 ? 's' : ''}` : '';
}

function setStatus(text, kind = '') {
  const t = $('statustext');
  if (t.textContent !== text) {
    t.textContent = text;
    t.style.animation = 'none';
    void t.offsetWidth; // restart the fade-in
    t.style.animation = '';
  }
  $('statusdot').className = 'dot ' + kind;
}

function updateButtons() {
  $('undo').disabled = mode === 'self' || !moves.some((_, i) => (i % 2 === 0 ? 'w' : 'b') === mode);
  $('pgn').disabled = moves.length === 0;
}

// ---------- move animation ----------

// Slide the piece now on `to` from where it stood on `from`, and fade out what it captured.
function animateMove(from, to, captured, capturedSq) {
  if (REDUCED_MOTION) return;
  const options = { duration: SLIDE_MS, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' };
  const slide = (a, b) => {
    const pc = elOf(b).querySelector('.pc');
    if (!pc) return;
    const ra = elOf(a).getBoundingClientRect();
    const rb = elOf(b).getBoundingClientRect();
    pc.classList.add('sliding');
    const anim = pc.animate(
      [{ transform: `translate(${ra.left - rb.left}px, ${ra.top - rb.top}px)` }, { transform: 'none' }],
      options
    );
    anim.onfinish = () => pc.classList.remove('sliding');
  };
  slide(from, to);
  // Castling: the rook moves too.
  const piece = pieces[to];
  if (piece && piece[1] === 'K' && Math.abs((to % 8) - (from % 8)) === 2) {
    const rank = Math.floor(to / 8) * 8;
    if (to % 8 === 6) slide(rank + 7, rank + 5);
    else slide(rank, rank + 3);
  }
  if (captured) {
    const ghost = pieceEl(captured);
    ghost.classList.add('captured');
    ghost.style.animationDelay = SLIDE_MS * 0.45 + 'ms';
    elOf(capturedSq).appendChild(ghost);
    setTimeout(() => ghost.remove(), SLIDE_MS + 500);
  }
}

// ---------- best-move arrow ----------

function setArrow(uci) {
  const line = $('bestarrow');
  if (!uci) {
    line.classList.remove('show');
    return;
  }
  const a = cellOf(sqIndex(uci.slice(0, 2)));
  const b = cellOf(sqIndex(uci.slice(2, 4)));
  const x1 = a.col + 0.5;
  const y1 = a.row + 0.5;
  let x2 = b.col + 0.5;
  let y2 = b.row + 0.5;
  // Stop short of the centre so the arrowhead sits inside the target square.
  const len = Math.hypot(x2 - x1, y2 - y1);
  x2 -= ((x2 - x1) / len) * 0.28;
  y2 -= ((y2 - y1) / len) * 0.28;
  for (const [k, v] of Object.entries({ x1, y1, x2, y2 })) line.setAttribute(k, v.toFixed(3));
  line.classList.add('show');
}

// ---------- engine analysis display ----------

function clearAnalysis() {
  $('depth').textContent = '–';
  $('score').textContent = '–';
  $('nps').textContent = '–';
  $('pv').textContent = "The engine's expected line appears here while it thinks.";
  setArrow(null);
  setEval(evalHist[evalHist.length - 1] || 0, null);
  drawGraph();
}

// `cp` and `mate` are from White's point of view.
function setEval(cp, mate) {
  let frac;
  let label;
  if (mate !== null) {
    frac = mate > 0 ? 1 : 0;
    label = 'M' + Math.abs(mate);
  } else {
    frac = 1 / (1 + Math.exp(-cp / 250));
    label = (Math.abs(cp) / 100).toFixed(1);
  }
  $('evalfill').style.height = (frac * 100).toFixed(1) + '%';
  $('evaltext').textContent = label;
  $('evalbar').classList.toggle('black-ahead', frac < 0.5);
}

// Once the game is over the bar shows the result: full for the winner, level for a draw.
function setFinalEval(result) {
  const frac = result.winner === 'w' ? 1 : result.winner === 'b' ? 0 : 0.5;
  $('evalfill').style.height = frac * 100 + '%';
  $('evaltext').textContent = result.pgn === '1/2-1/2' ? '½' : result.pgn;
  $('evalbar').classList.toggle('black-ahead', frac < 0.5);
  evalHist[moves.length] = result.winner === 'w' ? 1500 : result.winner === 'b' ? -1500 : 0;
  drawGraph();
}

function formatScore(cp, mate) {
  if (mate !== null) return (mate > 0 ? '+' : '-') + 'M' + Math.abs(mate);
  return (cp > 0 ? '+' : '') + (cp / 100).toFixed(2);
}

function setStat(id, text) {
  const el = $(id);
  if (el.textContent === text) return;
  el.textContent = text;
  if (id === 'depth' && !REDUCED_MOTION) {
    el.classList.remove('bump');
    void el.offsetWidth;
    el.classList.add('bump');
  }
}

function onInfo(line) {
  const t = line.split(' ');
  const get = (key) => {
    const i = t.indexOf(key);
    return i >= 0 ? t[i + 1] : null;
  };
  const sign = sideToMove() === 'w' ? 1 : -1;
  let cp = 0;
  let mate = null;
  const si = t.indexOf('score');
  if (t[si + 1] === 'mate') mate = sign * Number(t[si + 2]);
  else cp = sign * Number(t[si + 2]);
  const pvIndex = t.indexOf('pv');
  const pv = pvIndex >= 0 ? t.slice(pvIndex + 1).filter(Boolean) : [];
  const depth = Number(get('depth'));

  setStat('depth', String(depth));
  setStat('score', formatScore(cp, mate));
  setStat('nps', Math.round(Number(get('nps')) / 1000) + 'k/s');
  setEval(cp, mate);
  if (depth >= 4 && pv.length) setArrow(pv[0]);

  evalHist[moves.length] = mate !== null ? Math.sign(mate) * 1500 : cp;
  drawGraph();

  const sanLine = rules.san(pv.slice(0, 12));
  let n = Math.floor(moves.length / 2) + 1;
  let black = sideToMove() === 'b';
  const parts = [];
  sanLine.forEach((s, i) => {
    if (!black) parts.push(`<b>${n}.</b>`);
    else if (i === 0) parts.push(`<b>${n}…</b>`);
    parts.push(i === 0 ? `<span class="first">${s}</span>` : s);
    if (black) n++;
    black = !black;
  });
  $('pv').innerHTML = parts.join(' ');
}

// The evaluation over the game: White's advantage above the midline, Black's below.
function drawGraph() {
  const W = 300;
  const H = 80;
  const mid = H / 2;
  const plies = Math.max(evalHist.length - 1, 20);
  let last = 0;
  const pts = [];
  for (let i = 0; i < evalHist.length; i++) {
    if (evalHist[i] !== undefined) last = evalHist[i];
    const v = 2 / (1 + Math.exp(-last / 160)) - 1; // -1..1
    pts.push([(i / plies) * W, mid - v * (mid - 5)]);
  }
  if (pts.length === 1) pts.push([W / plies, pts[0][1]]);
  const line = 'M' + pts.map((p) => p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join(' L');
  const end = pts[pts.length - 1];
  const area = `${line} L${end[0].toFixed(1)} ${mid} L0 ${mid} Z`;
  $('gline').setAttribute('d', line);
  $('garea-w').setAttribute('d', area);
  $('garea-b').setAttribute('d', area);
  $('gdot').setAttribute('cx', end[0].toFixed(1));
  $('gdot').setAttribute('cy', end[1].toFixed(1));
}

// ---------- sound (synthesised, no audio files) ----------

let audio = null;
let noiseBuf = null;
let muted = localStorage.getItem('endgame-muted') === '1';

function audioCtx() {
  if (!audio) {
    try {
      audio = new (window.AudioContext || window.webkitAudioContext)();
    } catch (_) {
      return null;
    }
    noiseBuf = audio.createBuffer(1, audio.sampleRate * 0.2, audio.sampleRate);
    const d = noiseBuf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  }
  if (audio.state === 'suspended') audio.resume();
  return audio;
}

function knock(a, t, gain, freq) {
  const src = a.createBufferSource();
  src.buffer = noiseBuf;
  const f = a.createBiquadFilter();
  f.type = 'bandpass';
  f.frequency.value = freq;
  f.Q.value = 1.4;
  const g = a.createGain();
  g.gain.setValueAtTime(gain, t);
  g.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
  src.connect(f).connect(g).connect(a.destination);
  src.start(t);
  src.stop(t + 0.1);
  const o = a.createOscillator();
  o.frequency.setValueAtTime(freq / 8, t);
  o.frequency.exponentialRampToValueAtTime(freq / 16, t + 0.09);
  const og = a.createGain();
  og.gain.setValueAtTime(gain * 0.6, t);
  og.gain.exponentialRampToValueAtTime(0.001, t + 0.1);
  o.connect(og).connect(a.destination);
  o.start(t);
  o.stop(t + 0.12);
}

function tone(a, t, freq, dur, gain, type = 'sine') {
  const o = a.createOscillator();
  o.type = type;
  o.frequency.value = freq;
  const g = a.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(gain, t + 0.015);
  g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  o.connect(g).connect(a.destination);
  o.start(t);
  o.stop(t + dur + 0.02);
}

function sound(kind) {
  if (muted) return;
  const a = audioCtx();
  if (!a) return;
  const t = a.currentTime + 0.01;
  if (kind === 'move') knock(a, t, 0.55, 1300);
  else if (kind === 'capture') {
    knock(a, t, 0.7, 1700);
    knock(a, t + 0.05, 0.45, 900);
  } else if (kind === 'check') {
    knock(a, t, 0.55, 1300);
    tone(a, t + 0.04, 988, 0.22, 0.08, 'triangle');
  } else if (kind === 'win') {
    [523, 659, 784, 1047].forEach((f, i) => tone(a, t + i * 0.1, f, 0.35, 0.1, 'triangle'));
  } else if (kind === 'lose') {
    [440, 370, 294].forEach((f, i) => tone(a, t + i * 0.16, f, 0.4, 0.09, 'sine'));
  } else if (kind === 'draw') {
    [523, 659].forEach((f, i) => tone(a, t + i * 0.12, f, 0.4, 0.08, 'sine'));
  }
}

function setMuted(m) {
  muted = m;
  localStorage.setItem('endgame-muted', m ? '1' : '0');
  $('sound').classList.toggle('muted', m);
  $('sound').title = m ? 'Sound off' : 'Sound on';
}

// ---------- game flow ----------

function sync() {
  rules.setPosition(positionCmd());
  legal = rules.legal();
  readFen(rules.fen());
  render();
  renderMoves();
  updateButtons();
}

function play(uci, { animate = true } = {}) {
  const from = sqIndex(uci.slice(0, 2));
  const to = sqIndex(uci.slice(2, 4));
  let captured = pieces[to];
  let capturedSq = to;
  // En passant: a pawn moving diagonally to an empty square takes the pawn beside it.
  if (!captured && pieces[from] && pieces[from][1] === 'P' && from % 8 !== to % 8) {
    capturedSq = to + (pieces[from][0] === 'w' ? -8 : 8);
    captured = pieces[capturedSq];
  }
  const san = rules.san([uci])[0];
  sans.push(san);
  moves.push(uci);
  if (evalHist[moves.length] === undefined) evalHist[moves.length] = evalHist[moves.length - 1];
  selected = null;
  setArrow(null);
  sync();
  if (animate) animateMove(from, to, captured, capturedSq);
  sound(/[+#]$/.test(san) ? 'check' : captured ? 'capture' : 'move');
  afterMove();
}

function resultOf(status) {
  const winner = sideToMove() === 'w' ? 'b' : 'w';
  const name = winner === 'w' ? 'White' : 'Black';
  switch (status) {
    case 'checkmate': return { text: `Checkmate: ${name} wins`, pgn: winner === 'w' ? '1-0' : '0-1', winner, why: 'Checkmate' };
    case 'stalemate': return { text: 'Draw by stalemate', pgn: '1/2-1/2', why: 'Stalemate' };
    case 'draw50': return { text: 'Draw by the fifty-move rule', pgn: '1/2-1/2', why: 'Fifty-move rule' };
    case 'repetition': return { text: 'Draw by repetition', pgn: '1/2-1/2', why: 'Repetition' };
    case 'insufficient': return { text: 'Draw: insufficient material', pgn: '1/2-1/2', why: 'Insufficient material' };
    default: return null;
  }
}

function afterMove() {
  gameOver = resultOf(rules.status());
  if (gameOver) {
    setStatus(gameOver.text, 'over');
    setThinking(false);
    setFinalEval(gameOver);
    render();
    updateButtons();
    setTimeout(showResult, REDUCED_MOTION ? 0 : SLIDE_MS + 250);
    return;
  }
  if (mode === 'self' || sideToMove() !== mode) {
    if (mode === 'self' && moves.length > 0) {
      selfPlayTimer = setTimeout(startSearch, SELF_PLAY_PAUSE_MS);
    } else {
      startSearch();
    }
  } else {
    setStatus('Your move', 'you');
  }
}

function showResult() {
  if (!gameOver) return;
  const r = gameOver;
  let title;
  let text;
  let icon = '♚';
  if (!r.winner) {
    title = 'Draw';
    text = r.why;
    icon = '½';
    sound('draw');
  } else if (mode === 'self') {
    title = `${r.winner === 'w' ? 'White' : 'Black'} wins`;
    text = 'Checkmate';
    sound('win');
  } else if (r.winner === mode) {
    title = 'You win!';
    text = 'Checkmate. Nicely played.';
    icon = '♛';
    sound('win');
    confetti();
  } else {
    title = 'Endgame wins';
    text = 'Checkmate. Take back a few moves, or try a lower strength.';
    sound('lose');
  }
  $('resulticon').textContent = icon + TEXT;
  $('resulttitle').textContent = title;
  $('resulttext').textContent = text;
  $('result').classList.remove('hidden');
}

function setThinking(on) {
  thinking = on;
  $('thinking').classList.toggle('active', on);
}

function startSearch() {
  selfPlayTimer = null;
  const level = LEVELS[$('level').value];
  searchId++;
  setThinking(true);
  setStatus(
    mode === 'self' ? `Endgame is thinking for ${sideToMove() === 'w' ? 'White' : 'Black'}…` : 'Endgame is thinking…',
    'think'
  );
  worker.postMessage({ type: 'go', id: searchId, pos: positionCmd(), movetime: level.movetime, depth: level.depth });
}

function stopSearch() {
  clearTimeout(selfPlayTimer);
  selfPlayTimer = null;
  if (thinking) {
    worker.terminate();
    spawnWorker();
  }
  searchId++;
  setThinking(false);
}

function spawnWorker() {
  worker = new Worker('worker.js');
  worker.onmessage = ({ data }) => {
    if (data.id !== searchId) return; // from a search that was cancelled
    if (data.type === 'info') onInfo(data.line);
    else if (data.type === 'best') {
      setThinking(false);
      if (data.move && data.move !== '0000') play(data.move);
    }
  };
  worker.onerror = (e) => showError('The engine stopped unexpectedly: ' + (e.message || 'unknown error'));
  worker.postMessage({ type: 'init', module });
}

function setMode(value) {
  mode = value;
  const buttons = [...$('mode').querySelectorAll('button')];
  buttons.forEach((b, i) => {
    const on = b.dataset.value === value;
    b.setAttribute('aria-checked', String(on));
    if (on) $('mode').style.setProperty('--i', i);
  });
}

function newGame() {
  stopSearch();
  orientation = mode === 'b' ? 'b' : 'w';
  moves = [];
  sans = [];
  evalHist = [0];
  selected = null;
  gameOver = null;
  $('result').classList.add('hidden');
  $('promo').classList.add('hidden');
  worker.postMessage({ type: 'newgame' });
  clearAnalysis();
  sync();
  afterMove();
}

function takeBack() {
  if (mode === 'self') return;
  stopSearch();
  gameOver = null;
  $('result').classList.add('hidden');
  // Remove moves until it's the player's turn again, taking back at least one of theirs.
  do {
    moves.pop();
    sans.pop();
  } while (moves.length && sideToMove() !== mode);
  evalHist.length = moves.length + 1;
  selected = null;
  clearAnalysis();
  sync();
  afterMove();
}

function copyPgn() {
  const result = gameOver ? gameOver.pgn : '*';
  const name = (side) => (mode === 'self' || mode !== side ? 'Endgame' : 'Player');
  const date = new Date().toISOString().slice(0, 10).replace(/-/g, '.');
  let text = `[Event "Casual game"]\n[Site "Endgame web demo"]\n[Date "${date}"]\n[White "${name('w')}"]\n[Black "${name('b')}"]\n[Result "${result}"]\n\n`;
  const body = [];
  sans.forEach((s, i) => body.push((i % 2 === 0 ? `${i / 2 + 1}. ` : '') + s));
  body.push(result);
  text += body.join(' ') + '\n';
  navigator.clipboard.writeText(text).then(() => toast('PGN copied to the clipboard'), () => toast('Could not copy the PGN'));
}

function toast(text) {
  const el = document.createElement('div');
  el.className = 'toast';
  el.textContent = text;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 2000);
}

// ---------- confetti ----------

function confetti() {
  if (REDUCED_MOTION) return;
  const canvas = $('confetti');
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  canvas.width = innerWidth * dpr;
  canvas.height = innerHeight * dpr;
  ctx.scale(dpr, dpr);
  const colors = ['#f5b942', '#ffd88a', '#5eead4', '#ffffff', '#7189a6', '#e0912f'];
  const r = $('boardwrap').getBoundingClientRect();
  const parts = Array.from({ length: 180 }, () => ({
    x: r.left + r.width / 2,
    y: r.top + r.height / 2,
    vx: (Math.random() - 0.5) * 16,
    vy: -Math.random() * 15 - 4,
    w: 6 + Math.random() * 6,
    h: 4 + Math.random() * 6,
    a: Math.random() * Math.PI,
    va: (Math.random() - 0.5) * 0.4,
    c: colors[Math.floor(Math.random() * colors.length)],
  }));
  const start = performance.now();
  (function frame(now) {
    const t = now - start;
    ctx.clearRect(0, 0, innerWidth, innerHeight);
    ctx.globalAlpha = Math.max(0, 1 - t / 3200);
    for (const p of parts) {
      p.vy += 0.38;
      p.vx *= 0.985;
      p.x += p.vx;
      p.y += p.vy;
      p.a += p.va;
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(p.a);
      ctx.fillStyle = p.c;
      ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h * Math.abs(Math.cos(p.a * 2)));
      ctx.restore();
    }
    if (t < 3200) requestAnimationFrame(frame);
    else ctx.clearRect(0, 0, innerWidth, innerHeight);
  })(start);
}

// ---------- input: click to move, or drag and drop ----------

function squareFromPoint(x, y) {
  const r = boardEl.getBoundingClientRect();
  const col = Math.floor(((x - r.left) / r.width) * 8);
  const row = Math.floor(((y - r.top) / r.height) * 8);
  if (col < 0 || col > 7 || row < 0 || row > 7) return null;
  return squareAt(row * 8 + col);
}

function isTarget(from, to) {
  return legal.some((m) => m.startsWith(sqName(from) + sqName(to)));
}

function tryMove(from, to, animate) {
  const options = legal.filter((m) => m.startsWith(sqName(from) + sqName(to)));
  if (options.length === 0) return false;
  if (options.length === 1) {
    play(options[0], { animate });
  } else {
    askPromotion(options, animate);
  }
  return true;
}

function askPromotion(options, animate) {
  const box = $('promo');
  box.innerHTML = '';
  for (const p of ['q', 'r', 'b', 'n']) {
    const uci = options.find((m) => m.endsWith(p));
    if (!uci) continue;
    const btn = document.createElement('button');
    btn.appendChild(pieceEl(mode + p.toUpperCase()));
    btn.title = { q: 'Queen', r: 'Rook', b: 'Bishop', n: 'Knight' }[p];
    btn.onclick = () => {
      box.classList.add('hidden');
      play(uci, { animate });
    };
    box.appendChild(btn);
  }
  box.classList.remove('hidden');
}

boardEl.addEventListener('pointerdown', (e) => {
  audioCtx(); // browsers only allow sound after a user gesture
  if (!playersTurn()) return;
  const sq = squareFromPoint(e.clientX, e.clientY);
  if (sq === null) return;
  if (selected !== null && isTarget(selected, sq)) {
    tryMove(selected, sq, true);
    return;
  }
  const piece = pieces[sq];
  if (piece && piece[0] === mode) {
    selected = sq;
    drag = { from: sq, x: e.clientX, y: e.clientY, moved: false, ghost: null };
    boardEl.setPointerCapture(e.pointerId);
  } else {
    selected = null;
  }
  render();
});

boardEl.addEventListener('pointermove', (e) => {
  if (!drag) return;
  if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 5) return;
  if (!drag.moved) {
    drag.moved = true;
    drag.ghost = pieceEl(pieces[drag.from]);
    drag.ghost.className = 'ghost ' + pieces[drag.from][0];
    document.body.appendChild(drag.ghost);
    render();
  }
  drag.ghost.style.left = e.clientX + 'px';
  drag.ghost.style.top = e.clientY + 'px';
});

function endDrag(e) {
  if (!drag) return;
  const d = drag;
  drag = null;
  if (d.ghost) d.ghost.remove();
  if (d.moved && e) {
    const to = squareFromPoint(e.clientX, e.clientY);
    // A dropped piece is already where it lands, so it doesn't slide.
    if (to !== null && to !== d.from && tryMove(d.from, to, false)) return;
  }
  render();
}
boardEl.addEventListener('pointerup', endDrag);
boardEl.addEventListener('pointercancel', () => endDrag(null));

// ---------- controls ----------

$('newgame').onclick = newGame;
$('again').onclick = newGame;
$('review').onclick = () => $('result').classList.add('hidden');
$('mode').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b || b.dataset.value === mode) return;
  audioCtx();
  setMode(b.dataset.value);
  newGame();
});
$('undo').onclick = takeBack;
$('pgn').onclick = copyPgn;
$('flip').onclick = () => {
  orientation = orientation === 'w' ? 'b' : 'w';
  render();
  setArrow(null);
};
$('sound').onclick = () => {
  setMuted(!muted);
  if (!muted) sound('move');
};

function showError(text) {
  const o = $('overlay');
  o.classList.remove('hidden', 'gone');
  o.classList.add('error');
  o.innerHTML = `<p>${text}</p>`;
  setStatus('', 'over');
}

// Fade sections in as they scroll into view, counting the numbers up (or down).
function setupScrollReveal() {
  const count = (el) => {
    const target = Number(el.dataset.count);
    const from = el.dataset.from ? Number(el.dataset.from) : 0;
    const suffix = el.dataset.suffix || '';
    if (REDUCED_MOTION || target === from) return;
    const start = performance.now();
    const step = (now) => {
      const k = Math.min(1, (now - start) / 1400);
      const eased = 1 - Math.pow(1 - k, 3);
      el.textContent = Math.round(from + (target - from) * eased) + suffix;
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        e.target.classList.add('in');
        e.target.querySelectorAll('[data-count]').forEach(count);
        io.unobserve(e.target);
      }
    },
    { threshold: 0.25 }
  );
  document.querySelectorAll('.reveal-on-scroll').forEach((el) => io.observe(el));
}

// ---------- start-up ----------

async function loadModule() {
  if (WebAssembly.compileStreaming) {
    try {
      return await WebAssembly.compileStreaming(fetch('endgame.wasm'));
    } catch (_) {
      // Served without the application/wasm type: fall back to compiling the bytes.
    }
  }
  const response = await fetch('endgame.wasm');
  if (!response.ok) throw new Error(`could not download the engine (HTTP ${response.status})`);
  return WebAssembly.compile(await response.arrayBuffer());
}

async function main() {
  setMuted(muted);
  setupScrollReveal();
  buildBoard();
  readFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1');
  render();
  drawGraph();
  if (typeof WebAssembly !== 'object') {
    showError('This browser does not support WebAssembly.');
    return;
  }
  try {
    module = await loadModule();
    rules = await makeEngine(module, null);
  } catch (err) {
    showError('The engine could not start in this browser: ' + err.message);
    return;
  }
  spawnWorker();
  $('overlay').classList.add('gone');
  newGame();
}

main();
