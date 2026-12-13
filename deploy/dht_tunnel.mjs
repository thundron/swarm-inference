#!/usr/bin/env node
// dht_tunnel.mjs - HyperDHT Noise TCP bridge. No VPN, no public listening ports.
//   --expose NAME=HOST:PORT    serve a loopback TCP service over Noise streams
//   --forward LHOST:LPORT=PK   bind a loopback TCP port that tunnels to peer PK
// Needs Node 22+ and 'hyperdht' (NODE_PATH or local install). Loaded lazily so arg parsing works without it.
import net from 'node:net';
import fs from 'node:fs';
import crypto from 'node:crypto';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const requireCjs = createRequire(import.meta.url); // CJS require honours NODE_PATH
const LOOPBACK = new Set(['127.0.0.1', '::1', 'localhost']);
const HEX64 = /^[0-9a-fA-F]{64}$/;
const NAME = /^[A-Za-z0-9_.-]{1,64}$/;
const fail = (msg) => {
  throw new Error(msg);
};

function parseHostPort(spec, what) {
  const m = /^(?:\[([^\]]+)\]|([^:\s]+)):(\d{1,5})$/.exec(spec);
  if (!m) fail(`${what}: expected HOST:PORT, got "${spec}"`);
  if (Number(m[3]) > 65535) fail(`${what}: port out of range`);
  return { host: m[1] ?? m[2], port: Number(m[3]) };
}

function parseKey(hex, what) {
  if (!HEX64.test(hex)) fail(`${what}: expected 64 hex characters`);
  return hex.toLowerCase();
}

function requireLoopback(host, what) {
  if (!LOOPBACK.has(host)) fail(`${what}: host "${host}" is not loopback (only 127.0.0.1, ::1, localhost allowed)`);
}

// Pure, side-effect-free argument parser; throws Error on invalid input.
export function parseArgs(argv) {
  const cfg = { bootstrap: null, seedFile: null, allow: new Set(), expose: [], forward: [], statusFile: null };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const val = () => {
      const v = argv[++i];
      if (v === undefined) fail(`${flag} requires a value`);
      return v;
    };
    switch (flag) {
      case '--bootstrap': {
        const v = val();
        cfg.bootstrap = v === 'public' ? null : v.split(',').map((s) => parseHostPort(s.trim(), '--bootstrap'));
        break;
      }
      case '--seed-file': cfg.seedFile = val(); break;
      case '--allow-key': cfg.allow.add(parseKey(val(), '--allow-key')); break;
      case '--status-file': cfg.statusFile = val(); break;
      case '--expose': {
        const v = val();
        const eq = v.indexOf('=');
        if (eq < 1) fail(`--expose: expected NAME=HOST:PORT, got "${v}"`);
        const name = v.slice(0, eq);
        if (!NAME.test(name)) fail(`--expose: invalid service name "${name}"`);
        if (cfg.expose.some((e) => e.name === name)) fail(`--expose: duplicate name "${name}"`);
        const target = parseHostPort(v.slice(eq + 1), '--expose');
        requireLoopback(target.host, '--expose');
        if (target.port === 0) fail('--expose: target port must be non-zero');
        cfg.expose.push({ name, ...target });
        break;
      }
      case '--forward': {
        const v = val();
        const eq = v.indexOf('=');
        if (eq < 1) fail(`--forward: expected LISTEN=PEER_PUBKEY, got "${v}"`);
        const listen = parseHostPort(v.slice(0, eq), '--forward');
        requireLoopback(listen.host, '--forward');
        cfg.forward.push({ listen, peer: parseKey(v.slice(eq + 1), '--forward peer') });
        break;
      }
      default: fail(`unknown argument: ${flag}`);
    }
  }
  if (cfg.expose.length === 0 && cfg.forward.length === 0) fail('nothing to do: pass at least one --expose or --forward');
  return cfg;
}

// Seed file: 64 hex chars, mode 0600. Created with 0600 if absent.
function loadOrCreateSeed(path) {
  if (!fs.existsSync(path)) {
    const seed = crypto.randomBytes(32);
    fs.writeFileSync(path, `${seed.toString('hex')}\n`, { mode: 0o600, flag: 'wx' });
    return seed;
  }
  const mode = fs.statSync(path).mode & 0o777;
  if (mode & 0o077) fail(`seed file ${path} must be mode 0600 (found ${mode.toString(8)})`);
  const hex = fs.readFileSync(path, 'utf8').trim();
  if (!HEX64.test(hex)) fail(`seed file ${path} must contain 64 hex characters`);
  return Buffer.from(hex, 'hex');
}

function writeAtomic(path, text) {
  const tmp = `${path}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, text, { mode: 0o600 });
  fs.renameSync(tmp, path);
}

// One direction of the bridge: data with backpressure, graceful half-close on 'end'.
function pump(src, dst) {
  src.on('data', (chunk) => {
    if (!dst.write(chunk)) {
      src.pause();
      dst.once('drain', () => src.resume());
    }
  });
  // Peer finished sending (FIN): half-close the other side so pending responses still flush.
  src.on('end', () => dst.end());
}

// Bidirectional bridge. Error on either side destroys both; a normal 'end' only half-closes.
function link(a, b, sockets) {
  let torn = false;
  const tear = () => {
    if (torn) return;
    torn = true;
    a.destroy();
    b.destroy();
  };
  for (const s of [a, b]) {
    sockets.add(s);
    // Attach error listeners immediately so ECONNRESET is never an uncaught exception.
    s.on('error', tear);
    s.once('close', () => {
      sockets.delete(s);
      tear();
    });
  }
  pump(a, b);
  pump(b, a);
}

// Starts DHT, exposed servers and forwarders. Resolves with { ready, close }.
export async function start(cfg, log = () => {}) {
  const DHT = requireCjs('hyperdht');
  const seed = cfg.seedFile ? loadOrCreateSeed(cfg.seedFile) : null;
  // Loopback-only testnet: bind to 127.0.0.1 so HyperDHT does not advertise a LAN/Tailscale IP
  // (hyperdht 6.35+ otherwise fails with HOLEPUNCH_ABORTED). Public DHT / non-loopback: no host.
  const loopbackBootstrap = Array.isArray(cfg.bootstrap) && cfg.bootstrap.every((b) => LOOPBACK.has(b.host));
  const dht = new DHT({
    ...(cfg.bootstrap ? { bootstrap: cfg.bootstrap } : {}),
    ...(loopbackBootstrap ? { port: 0, host: '127.0.0.1' } : {}),
    ...(seed ? { keyPair: DHT.keyPair(seed) } : {}),
  });
  const sockets = new Set();
  const servers = [];
  const listeners = [];
  let closed = false;
  const close = async () => {
    if (closed) return;
    closed = true;
    for (const l of listeners) l.close();
    for (const s of sockets) s.destroy();
    await Promise.allSettled(servers.map((s) => s.close()));
    await dht.destroy();
  };

  try {
    await dht.ready();
    const exposed = {};
    for (const { name, host, port } of cfg.expose) {
      // Each service needs its own keypair (HyperDHT rejects reusing the default one).
      const kpSeed = seed
        ? crypto.createHash('sha256').update(seed).update(`expose:${name}`).digest()
        : crypto.randomBytes(32);
      const kp = DHT.keyPair(kpSeed);
      // Firewall runs before any local TCP socket is opened; returning true rejects the peer.
      const server = dht.createServer(
        { firewall: (pk) => cfg.allow.size > 0 && !cfg.allow.has(pk.toString('hex')) },
        (noise) => link(noise, net.connect({ host, port }), sockets),
      );
      servers.push(server);
      await server.listen(kp);
      exposed[name] = server.publicKey.toString('hex');
      log(`exposed ${name} -> ${host}:${port}`);
    }

    const forwards = [];
    for (const { listen, peer } of cfg.forward) {
      const peerBuf = Buffer.from(peer, 'hex');
      const srv = net.createServer({ allowHalfOpen: true }, (local) => {
        local.pause();
        sockets.add(local);
        let localClosed = false;
        local.once('close', () => {
          localClosed = true;
          sockets.delete(local);
        });
        local.on('error', () => {
          localClosed = true;
          local.destroy();
        });
        const attempt = (n) => {
          if (localClosed || local.destroyed) return;
          const noise = dht.connect(peerBuf);
          let opened = false;
          noise.once('open', () => {
            opened = true;
            if (localClosed || local.destroyed) {
              noise.destroy();
              return;
            }
            link(local, noise, sockets);
            local.resume();
          });
          const onFail = () => {
            if (opened) return;
            noise.destroy();
            if (n < 3 && !localClosed && !local.destroyed) {
              setTimeout(() => attempt(n + 1), 150 * n);
            } else {
              local.destroy();
            }
          };
          noise.once('error', onFail);
          noise.once('close', onFail);
        };
        attempt(1);
      });
      listeners.push(srv);
      await new Promise((resolve, reject) => {
        srv.once('error', reject);
        srv.listen(listen.port, listen.host, () => {
          srv.off('error', reject);
          resolve();
        });
      });
      const host = listen.host.includes(':') ? `[${listen.host}]` : listen.host;
      forwards.push({ listen: `${host}:${srv.address().port}`, peer });
      log(`forward ${host}:${srv.address().port} -> ${peer}`);
    }

    const ready = {
      ready: true,
      clientPublicKey: dht.defaultKeyPair.publicKey.toString('hex'),
      exposed,
      forwards,
    };
    return { ready, close };
  } catch (err) {
    await close();
    throw err;
  }
}

async function main(argv) {
  let cfg;
  try {
    cfg = parseArgs(argv);
  } catch (err) {
    process.stderr.write(`dht_tunnel: ${err.message}\n`);
    process.exit(2);
  }
  if (cfg.allow.size === 0 && cfg.expose.length > 0) {
    process.stderr.write('dht_tunnel: warning: no --allow-key; any peer knowing a service key may connect\n');
  }
  let handle;
  try {
    handle = await start(cfg, (m) => process.stderr.write(`dht_tunnel: ${m}\n`));
  } catch (err) {
    process.stderr.write(`dht_tunnel: startup failed: ${err.message}\n`);
    process.exit(1);
  }
  if (cfg.statusFile) writeAtomic(cfg.statusFile, `${JSON.stringify(handle.ready)}\n`);
  process.stdout.write(`${JSON.stringify(handle.ready)}\n`);
  const shutdown = () => handle.close().finally(() => process.exit(0));
  process.once('SIGINT', shutdown);
  process.once('SIGTERM', shutdown);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) main(process.argv.slice(2));
