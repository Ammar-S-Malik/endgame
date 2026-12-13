// The search runs here so the page stays responsive while the engine thinks. A search can't
// be interrupted from outside (the worker is busy until it returns), so the page stops one
// by terminating this worker and starting a new one.

importScripts('engine.js');

let engine = null;
let currentId = 0;
let resolveReady;
const ready = new Promise((resolve) => (resolveReady = resolve));

onmessage = async ({ data }) => {
  if (data.type === 'init') {
    engine = await makeEngine(data.module, (line) => postMessage({ type: 'info', id: currentId, line }));
    resolveReady();
    postMessage({ type: 'ready' });
    return;
  }
  await ready;
  if (data.type === 'newgame') {
    engine.newGame();
  } else if (data.type === 'go') {
    currentId = data.id;
    engine.setPosition(data.pos);
    const move = engine.go(data.movetime, data.depth);
    postMessage({ type: 'best', id: data.id, move });
  }
};
