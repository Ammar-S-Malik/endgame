// A thin JavaScript wrapper over the engine's WebAssembly exports (see web/src/lib.rs).
// Loaded both by the page (for the rules: legal moves, notation, game status) and by the
// search worker, so it is a classic script that defines one global function.

/* exported makeEngine */
function makeEngine(module, onInfo) {
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  let exports = null;

  const imports = {
    env: {
      host_now_ms: () => performance.now(),
      host_emit: (ptr, len) => {
        if (onInfo) onInfo(dec.decode(new Uint8Array(exports.memory.buffer, ptr, len)));
      },
    },
  };

  return WebAssembly.instantiate(module, imports).then((instance) => {
    exports = instance.exports;
    const e = exports;
    // eg_input may grow the memory, so read `memory.buffer` only after calling it.
    const put = (s) => {
      const bytes = enc.encode(s);
      const ptr = e.eg_input(bytes.length);
      new Uint8Array(e.memory.buffer, ptr, bytes.length).set(bytes);
      return bytes.length;
    };
    const out = (ptr) => dec.decode(new Uint8Array(e.memory.buffer, ptr, e.eg_out_len()));
    const list = (s) => (s ? s.split(' ') : []);

    e.eg_init();
    return {
      newGame: () => e.eg_new_game(),
      setPosition: (pos) => e.eg_set_position(put(pos)) === 1,
      legal: () => list(out(e.eg_legal())),
      san: (moves) => list(out(e.eg_san(put(moves.join(' '))))),
      status: () => out(e.eg_status()),
      fen: () => out(e.eg_fen()),
      go: (movetimeMs, depth) => out(e.eg_go(movetimeMs, depth)),
    };
  });
}
