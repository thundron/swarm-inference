// Run: node --test deploy/test_dht_tunnel.mjs
// Validation tests are offline. The loopback HyperDHT integration test is opt-in:
//   DHT_TUNNEL_INTEGRATION=1 NODE_PATH=/path/to/node_modules node --test deploy/test_dht_tunnel.mjs
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import net from 'node:net';
import http from 'node:http';
import { createRequire } from 'node:module';
import { parseArgs, start } from './dht_tunnel.mjs';

const KEY = 'ab'.repeat(32);
const LOOPBACK = '127.0.0.1';

describe('parseArgs validation (offline)', () => {
  test('rejects 0.0.0.0 and other non-loopback --forward listen hosts', () => {
    assert.throws(() => parseArgs(['--forward', `0.0.0.0:18701=${KEY}`]), /not loopback/);
    assert.throws(() => parseArgs(['--forward', `[::]:18701=${KEY}`]), /not loopback/);
    assert.throws(() => parseArgs(['--forward', `192.0.2.5:18701=${KEY}`]), /not loopback/);
  });

  test('accepts loopback --forward listen hosts', () => {
    const cfg = parseArgs(['--forward', `127.0.0.1:18701=${KEY}`]);
    assert.equal(cfg.forward[0].listen.host, '127.0.0.1');
    assert.equal(cfg.forward[0].listen.port, 18701);
    assert.equal(parseArgs(['--forward', `[::1]:0=${KEY}`]).forward[0].listen.host, '::1');
  });

  test('rejects non-loopback --expose targets (no open LAN/SSRF proxy)', () => {
    assert.throws(() => parseArgs(['--expose', 'svc=192.0.2.10:8080']), /not loopback/);
    assert.throws(() => parseArgs(['--expose', 'svc=0.0.0.0:8080']), /not loopback/);
    assert.throws(() => parseArgs(['--expose', 'svc=example.com:443']), /not loopback/);
  });

  test('accepts loopback --expose targets', () => {
    const cfg = parseArgs(['--expose', 'voter=127.0.0.1:8080']);
    assert.deepEqual(cfg.expose, [{ name: 'voter', host: '127.0.0.1', port: 8080 }]);
  });

  test('rejects invalid hex keys', () => {
    assert.throws(() => parseArgs(['--allow-key', 'zz'.repeat(32)]), /64 hex/);
    assert.throws(() => parseArgs(['--allow-key', 'ab'.repeat(31)]), /64 hex/);
    assert.throws(() => parseArgs(['--forward', `127.0.0.1:1=${'g'.repeat(64)}`]), /64 hex/);
    assert.throws(() => parseArgs(['--forward', '127.0.0.1:1=abcd']), /64 hex/);
  });

  test('accepts valid allow-key and repeatable flags', () => {
    const cfg = parseArgs(['--allow-key', KEY, '--allow-key', 'CD'.repeat(32), '--expose', 'a=127.0.0.1:1']);
    assert.equal(cfg.allow.size, 2);
    assert.ok(cfg.allow.has('cd'.repeat(32)));
  });

  test('bootstrap: public default, host:port list otherwise', () => {
    assert.equal(parseArgs(['--bootstrap', 'public', '--expose', 'a=127.0.0.1:1']).bootstrap, null);
    const cfg = parseArgs(['--bootstrap', '127.0.0.1:49737,127.0.0.1:49738', '--expose', 'a=127.0.0.1:1']);
    assert.deepEqual(cfg.bootstrap, [
      { host: '127.0.0.1', port: 49737 },
      { host: '127.0.0.1', port: 49738 },
    ]);
  });

  test('rejects malformed specs, duplicates, unknown flags and empty config', () => {
    assert.throws(() => parseArgs(['--expose', 'noequals']), /NAME=HOST:PORT/);
    assert.throws(() => parseArgs(['--expose', 'bad name=127.0.0.1:1']), /invalid service name/);
    assert.throws(() => parseArgs(['--expose', 'a=127.0.0.1:1', '--expose', 'a=127.0.0.1:2']), /duplicate/);
    assert.throws(() => parseArgs(['--expose', 'a=127.0.0.1:99999']), /out of range/);
    assert.throws(() => parseArgs(['--expose', 'a=127.0.0.1:0']), /non-zero/);
    assert.throws(() => parseArgs(['--bogus']), /unknown argument/);
    assert.throws(() => parseArgs(['--allow-key']), /requires a value/);
    assert.throws(() => parseArgs([]), /nothing to do/);
  });
});

// ---- opt-in loopback integration -------------------------------------------

const require = createRequire(import.meta.url);
let resolvable = true;
try {
  require.resolve('hyperdht');
  require.resolve('hyperdht/testnet');
} catch {
  resolvable = false;
}
const enabled = process.env.DHT_TUNNEL_INTEGRATION === '1' && resolvable;

function roundTrip(port, msg, timeoutMs = 30000) {
  return new Promise((resolve) => {
    const s = net.connect(port, LOOPBACK);
    let data = '';
    const timer = setTimeout(() => {
      s.destroy();
      resolve(data);
    }, timeoutMs);
    s.on('connect', () => s.write(msg));
    s.on('data', (d) => {
      data += d;
      if (data.length >= msg.length) {
        clearTimeout(timer);
        s.destroy();
        resolve(data);
      }
    });
    s.on('error', () => {});
    s.on('close', () => {
      clearTimeout(timer);
      resolve(data);
    });
  });
}

// Real HTTP/1.1 GET through the tunnel; collects the full (possibly chunked) body.
function httpGet(port, path, timeoutMs = 30000) {
  return new Promise((resolve, reject) => {
    const req = http.get(
      { host: LOOPBACK, port, path, headers: { connection: 'close' }, timeout: timeoutMs },
      (res) => {
        let body = '';
        res.setEncoding('utf8');
        res.on('data', (d) => {
          body += d;
        });
        res.on('error', reject);
        res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body }));
      },
    );
    req.on('timeout', () => req.destroy(new Error(`HTTP GET ${path} timed out`)));
    req.on('error', reject);
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Local HTTP service: a JSON endpoint and a chunked multi-line NDJSON stream.
function makeWebService() {
  return http.createServer(async (req, res) => {
    if (req.url === '/json') {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ ok: true, path: req.url }));
      return;
    }
    if (req.url === '/ndjson') {
      // No content-length: Node uses chunked transfer-encoding; one NDJSON line per chunk.
      res.writeHead(200, { 'content-type': 'application/x-ndjson' });
      for (let n = 1; n <= 3; n++) {
        res.write(`${JSON.stringify({ n })}\n`);
        await sleep(20);
      }
      res.end();
      return;
    }
    res.writeHead(404, { 'content-length': '0' });
    res.end();
  });
}

test(
  'loopback HyperDHT round trip, allowlist rejection, HTTP JSON and chunked NDJSON',
  {
    skip: enabled ? false : 'set DHT_TUNNEL_INTEGRATION=1 and NODE_PATH to a dir containing hyperdht',
    timeout: 180000,
  },
  async () => {
    const createTestnet = require('hyperdht/testnet');
    const testnet = await createTestnet(3);
    const echo = net.createServer((s) => s.pipe(s));
    await new Promise((r) => echo.listen(0, LOOPBACK, r));
    const echoPort = echo.address().port;
    const web = makeWebService();
    await new Promise((r) => web.listen(0, LOOPBACK, r));
    const webPort = web.address().port;
    const bootstrap = testnet.bootstrap;
    const closers = [];
    try {
      const svc = await start({
        ...parseArgs([
          '--expose', `echo=127.0.0.1:${echoPort}`,
          '--expose', `web=127.0.0.1:${webPort}`,
        ]),
        bootstrap,
      });
      closers.push(svc.close);
      const cli = await start({
        ...parseArgs([
          '--forward', `127.0.0.1:0=${svc.ready.exposed.echo}`,
          '--forward', `127.0.0.1:0=${svc.ready.exposed.web}`,
        ]),
        bootstrap,
      });
      closers.push(cli.close);
      const echoLocal = Number(cli.ready.forwards[0].listen.split(':').pop());
      const webLocal = Number(cli.ready.forwards[1].listen.split(':').pop());

      // (a) echo round trip over the tunnel
      assert.equal(await roundTrip(echoLocal, 'ping'), 'ping');

      // (b) real HTTP/1.1 JSON GET over the tunnel
      const json = await httpGet(webLocal, '/json');
      assert.equal(json.status, 200);
      assert.deepEqual(JSON.parse(json.body), { ok: true, path: '/json' });

      // (b) chunked multi-line NDJSON stream over the tunnel
      const nd = await httpGet(webLocal, '/ndjson');
      assert.equal(nd.status, 200);
      assert.match(String(nd.headers['transfer-encoding'] ?? ''), /chunked/i);
      const lines = nd.body.split('\n').filter(Boolean).map((l) => JSON.parse(l));
      assert.deepEqual(lines, [{ n: 1 }, { n: 2 }, { n: 3 }]);

      // (a) unauthorized peer is rejected by the allowlist
      const locked = await start({
        ...parseArgs(['--expose', `echo=127.0.0.1:${echoPort}`, '--allow-key', 'cd'.repeat(32)]),
        bootstrap,
      });
      closers.push(locked.close);
      const cli2 = await start({
        ...parseArgs(['--forward', `127.0.0.1:0=${locked.ready.exposed.echo}`]),
        bootstrap,
      });
      closers.push(cli2.close);
      const port2 = Number(cli2.ready.forwards[0].listen.split(':').pop());
      assert.equal(await roundTrip(port2, 'nope', 15000), '');
    } finally {
      for (const c of closers.reverse()) await c();
      await new Promise((r) => echo.close(r));
      await new Promise((r) => web.close(r));
      await testnet.destroy();
    }
  },
);
