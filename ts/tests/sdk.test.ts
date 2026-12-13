import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  CloudSink,
  HybridSink,
  LocalCas,
  LocalSink,
  SystemTelemetrySampler,
  assertValidDigest,
  canonicalManifestJson,
  digestBuffer,
  digestPath,
  inspectLeRobotDataset,
  inspectMcap,
  newId,
  sampleSystemMetrics,
  scrubGitUrl,
  startRun,
  syncLocalRuns,
  withRun,
} from '../src/index.js';
import { runCli } from '../src/cli.js';

const tmpDirs: string[] = [];

function makeTmpDir(prefix = 'torq-sdk-test-'): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
  tmpDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tmpDirs.length > 0) {
    const dir = tmpDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

interface MockRequest {
  method: string;
  url: string;
  headers: http.IncomingHttpHeaders;
  body: unknown;
}

async function startMockServer(
  handler?: (req: MockRequest, res: http.ServerResponse) => boolean | void,
): Promise<{
  url: string;
  requests: MockRequest[];
  close: () => Promise<void>;
}> {
  const requests: MockRequest[] = [];
  const projects = new Map<string, { id: string; name: string }>();

  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', () => {
      const raw = Buffer.concat(chunks).toString('utf8');
      let body: unknown = undefined;
      if (raw) {
        try {
          body = JSON.parse(raw);
        } catch {
          body = raw;
        }
      }
      const record: MockRequest = {
        method: req.method ?? 'GET',
        url: req.url ?? '/',
        headers: req.headers,
        body,
      };
      requests.push(record);

      if (handler && handler(record, res) === true) return;

      const send = (status: number, payload: unknown) => {
        res.writeHead(status, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(payload));
      };

      if (record.method === 'GET' && record.url === '/v1/projects') {
        send(200, { items: [...projects.values()] });
      } else if (record.method === 'POST' && record.url === '/v1/projects') {
        const name = (body as { name: string }).name;
        const proj = { id: newId('prj'), name };
        projects.set(name, proj);
        send(201, proj);
      } else if (record.method === 'POST' && record.url === '/v1/runs') {
        send(201, { id: newId('run'), ...(body as Record<string, unknown>) });
      } else if (record.method === 'POST' && record.url === '/v1/artifacts') {
        send(201, { id: newId('art'), ...(body as Record<string, unknown>) });
      } else if (record.method === 'PUT' && /^\/v1\/runs\/[^/]+\/summary$/.test(record.url)) {
        send(200, { ok: true });
      } else if (record.method === 'POST' && /^\/v1\/runs\/[^/]+\/(metrics|events|outputs|finish)$/.test(record.url)) {
        send(200, { ok: true });
      } else if (/^\/v1\/runs\/[^/]+\/summary$/.test(record.url)) {
        send(405, { error: 'method not allowed (expected PUT)' });
      } else {
        send(404, { error: 'not found' });
      }
    });
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  if (!addr || typeof addr === 'string') throw new Error('Failed to bind mock server');
  return {
    url: `http://127.0.0.1:${addr.port}`,
    requests,
    close: () => new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

function buildMcapRecord(opcode: number, payload: Buffer): Buffer {
  const header = Buffer.alloc(9);
  header[0] = opcode;
  header.writeBigUInt64LE(BigInt(payload.length), 1);
  return Buffer.concat([header, payload]);
}

function u32Str(s: string): Buffer {
  const b = Buffer.from(s, 'utf8');
  const len = Buffer.alloc(4);
  len.writeUInt32LE(b.length, 0);
  return Buffer.concat([len, b]);
}

function buildMcapFixture(filePath: string): void {
  const magic = Buffer.from([0x89, 0x4d, 0x43, 0x41, 0x50, 0x30, 0x0d, 0x0a]);
  const headerPayload = Buffer.concat([u32Str('ros2'), u32Str('torq-test-writer')]);

  const makeSchema = (id: number, name: string, encoding: string): Buffer => {
    const idBuf = Buffer.alloc(2);
    idBuf.writeUInt16LE(id, 0);
    return buildMcapRecord(0x03, Buffer.concat([idBuf, u32Str(name), u32Str(encoding), u32Str('msg def')]));
  };

  const makeChannel = (id: number, schemaId: number, topic: string, encoding: string): Buffer => {
    const ids = Buffer.alloc(4);
    ids.writeUInt16LE(id, 0);
    ids.writeUInt16LE(schemaId, 2);
    const emptyMap = Buffer.alloc(4);
    return buildMcapRecord(0x04, Buffer.concat([ids, u32Str(topic), u32Str(encoding), emptyMap]));
  };

  // Raw message payload with secret string that must never appear in inspection output
  const secretMessage = buildMcapRecord(0x05, Buffer.from('TOP_SECRET_RAW_PAYLOAD_DO_NOT_LEAK', 'utf8'));

  const content = Buffer.concat([
    magic,
    buildMcapRecord(0x01, headerPayload),
    makeSchema(1, 'sensor_msgs/msg/JointState', 'ros2msg'),
    makeSchema(2, 'geometry_msgs/msg/TwistStamped', 'ros2msg'),
    makeSchema(3, 'sensor_msgs/msg/CompressedImage', 'ros2msg'),
    makeSchema(4, 'sensor_msgs/msg/PointCloud2', 'ros2msg'),
    makeSchema(5, 'sensor_msgs/msg/Imu', 'ros2msg'),
    makeChannel(10, 1, '/joint_states', 'cdr'),
    makeChannel(11, 2, '/cmd_vel', 'cdr'),
    makeChannel(12, 3, '/camera/front/compressed', 'cdr'),
    secretMessage,
    magic,
  ]);
  fs.writeFileSync(filePath, content);
}

describe('LocalSink & CAS', () => {
  it('logs runs, metrics, events, summary, artifacts and deduplicates in CAS', async () => {
    const root = makeTmpDir();
    const localDir = path.join(root, '.torq');
    const sampleFile = path.join(root, 'weights.bin');
    fs.writeFileSync(sampleFile, Buffer.from('checkpoint-bytes-v1'));

    let runId = '';
    let firstDigest = '';

    await withRun(
      {
        project: 'manipulation',
        name: 'pick-place-local',
        mode: 'local',
        localDir,
        params: { lr: 1e-4, batch_size: 32 },
        tags: ['so100', 'act'],
        captureGit: false,
      },
      async (run) => {
        runId = run.id;
        run.log({ loss: 0.9, reward: 0.1 }, 0);
        run.log({ loss: 0.4, reward: 0.6 }, 1);
        run.event('Epoch finished', 'info', { epoch: 1 });
        await run.summary({ final_loss: 0.4 });
        const art = await run.logArtifact(sampleFile, {
          role: 'checkpoint',
          kind: 'model.checkpoint',
          name: 'policy-ckpt',
        });
        firstDigest = art.digest;
      },
    );

    const runDir = path.join(localDir, 'runs', runId);
    const runJson = JSON.parse(fs.readFileSync(path.join(runDir, 'run.json'), 'utf8'));
    expect(runJson.status).toBe('succeeded');
    expect(runJson.project).toBe('manipulation');
    expect(runJson.summary.final_loss).toBe(0.4);
    expect(runJson.ended_at).toBeTruthy();

    const metrics = fs
      .readFileSync(path.join(runDir, 'metrics.jsonl'), 'utf8')
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
    expect(metrics).toHaveLength(4);
    expect(metrics[0].key).toBe('loss');
    expect(metrics[3].value).toBe(0.6);

    const events = fs
      .readFileSync(path.join(runDir, 'events.jsonl'), 'utf8')
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
    expect(events).toHaveLength(1);
    expect(events[0].message).toBe('Epoch finished');

    const artifacts = JSON.parse(fs.readFileSync(path.join(runDir, 'artifacts.json'), 'utf8'));
    expect(artifacts).toHaveLength(1);
    expect(artifacts[0].digest).toBe(firstDigest);

    // CAS deduplication check
    const cas = new LocalCas(path.join(localDir, 'cas'));
    expect(cas.has(firstDigest)).toBe(true);
    const secondPut = cas.put(sampleFile);
    expect(secondPut.deduplicated).toBe(true);
    expect(secondPut.digest).toBe(firstDigest);
  });

  it('computes single-file and directory manifest digests matching canonicalManifestJson (M11)', () => {
    const dir = makeTmpDir();
    fs.writeFileSync(path.join(dir, 'b.txt'), 'bravo');
    fs.mkdirSync(path.join(dir, 'sub'));
    fs.writeFileSync(path.join(dir, 'sub', 'a.txt'), 'alpha');

    const res = digestPath(dir);
    expect(res.manifest).toHaveLength(2);
    const expectedCanonical = canonicalManifestJson(res.manifest!);
    expect(res.digest).toBe(digestBuffer(Buffer.from(expectedCanonical, 'utf8')));
    expect(res.sizeBytes).toBe(10);

    // Single file must ALSO hash via canonicalManifestJson([[basename, size, sha256Hex]])
    // so a standalone file and a directory containing only that file share the exact same digest
    const singleDir = makeTmpDir();
    const singleFile = path.join(singleDir, 'episode.bin');
    fs.writeFileSync(singleFile, 'hello-torq');
    const fileRes = digestPath(singleFile);
    const dirRes = digestPath(singleDir);
    expect(fileRes.digest).toBe(dirRes.digest);
    expect(fileRes.manifest).toEqual(dirRes.manifest);
  });
});

describe('CloudSink batching, retry, and re-queue', () => {
  it('retries transient 503 errors and re-queues without data loss when retries exhaust', async () => {
    let metricAttempts = 0;
    const receivedPoints: Array<{ key: string; step: number; value: number }> = [];

    const mock = await startMockServer((req, res) => {
      if (req.method === 'POST' && req.url.endsWith('/metrics')) {
        metricAttempts++;
        // Fail first 3 attempts (exhausts maxRetries: 1 -> 2 attempts on first flush, plus 1 on second flush)
        if (metricAttempts <= 3) {
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'service unavailable' }));
          return true;
        }
        const pts = (req.body as { points: Array<{ key: string; step: number; value: number }> }).points;
        receivedPoints.push(...pts);
      }
      return false;
    });

    try {
      const sink = new CloudSink({
        serverUrl: mock.url,
        apiKey: 'tq_test_secret_key',
        batchSize: 50,
        flushIntervalMs: 60_000,
        maxRetries: 1,
        retryBaseMs: 5,
      });

      const runId = await sink.startRun({
        id: newId('run'),
        project: 'cloud-proj',
        name: 'retry-test',
        params: {},
        tags: [],
        createdAt: new Date().toISOString(),
      });

      // Verify Bearer header sent
      const runReq = mock.requests.find((r) => r.method === 'POST' && r.url === '/v1/runs');
      expect(runReq?.headers.authorization).toBe('Bearer tq_test_secret_key');

      sink.logMetrics(runId, [
        { key: 'loss', step: 0, value: 1.5 },
        { key: 'loss', step: 1, value: 0.8 },
        { key: 'loss', step: 2, value: 0.3 },
      ]);

      // First flush fails after maxRetries=1 (attempts 1 & 2) -> points must be re-queued!
      await expect(sink.flush()).rejects.toThrow(/503/);
      expect(sink.pendingCount).toBe(3);

      // Second flush fails on attempt 3, retries on attempt 4 and succeeds!
      await sink.flush();
      expect(sink.pendingCount).toBe(0);
      expect(receivedPoints.map((p) => p.step)).toEqual([0, 1, 2]);
      expect(receivedPoints.map((p) => p.value)).toEqual([1.5, 0.8, 0.3]);

      await sink.finishRun(runId, { status: 'succeeded', summary: { loss: 0.3 } });
      await sink.close();
    } finally {
      await mock.close();
    }
  });
});

describe('HybridSink offline resilience & syncLocalRuns', () => {
  it('degrades gracefully offline and syncs cleanly later without duplicating on re-sync', async () => {
    const root = makeTmpDir();
    const localDir = path.join(root, '.torq');
    const artifactFile = path.join(root, 'rollout.bin');
    fs.writeFileSync(artifactFile, 'robot-telemetry-blob');

    // Point HybridSink at a guaranteed unreachable port
    const hybrid = new HybridSink(localDir, {
      serverUrl: 'http://127.0.0.1:1',
      maxRetries: 0,
      retryBaseMs: 5,
    });

    const run = await startRun({
      project: 'field-ops',
      name: 'offline-robot-run',
      mode: 'hybrid',
      sink: hybrid,
      captureGit: false,
      params: { robot: 'unitree-g1' },
    });

    run.log({ 'ctrl/err': 0.02 }, 0);
    run.event('Wi-Fi dropped, continuing locally', 'warn');
    await run.logArtifact(artifactFile, {
      role: 'recording',
      kind: 'robotics.raw',
      name: 'rollout-01',
    });
    await run.finish({ status: 'succeeded', summary: { 'ctrl/err': 0.02 } });

    expect(hybrid.lastCloudError).toBeTruthy();
    const localRunDir = path.join(localDir, 'runs', run.id);
    expect(fs.existsSync(path.join(localRunDir, 'run.json'))).toBe(true);
    expect(fs.existsSync(path.join(localRunDir, '.synced.json'))).toBe(false);

    // Now bring up a mock Torq server and sync local runs
    const mock = await startMockServer();
    try {
      const firstSync = await syncLocalRuns(localDir, {
        serverUrl: mock.url,
        apiKey: 'tq_sync_key',
        retryBaseMs: 5,
      });
      expect(firstSync.synced).toHaveLength(1);
      expect(firstSync.skipped).toHaveLength(0);
      expect(firstSync.failed).toHaveLength(0);
      expect(fs.existsSync(path.join(localRunDir, '.synced.json'))).toBe(true);

      const endpoints = mock.requests.map((r) => `${r.method} ${r.url}`);
      expect(endpoints.some((e) => e === 'POST /v1/projects')).toBe(true);
      expect(endpoints.some((e) => e === 'POST /v1/runs')).toBe(true);
      expect(endpoints.some((e) => e === 'POST /v1/artifacts')).toBe(true);
      expect(endpoints.some((e) => /POST \/v1\/runs\/.*\/outputs$/.test(e))).toBe(true);
      expect(endpoints.some((e) => /POST \/v1\/runs\/.*\/metrics$/.test(e))).toBe(true);
      expect(endpoints.some((e) => /POST \/v1\/runs\/.*\/events$/.test(e))).toBe(true);
      expect(endpoints.some((e) => /POST \/v1\/runs\/.*\/finish$/.test(e))).toBe(true);

      // Second sync is idempotent: skips already-synced run with zero new POSTs
      const countBefore = mock.requests.length;
      const secondSync = await syncLocalRuns(localDir, { serverUrl: mock.url });
      expect(secondSync.synced).toHaveLength(0);
      expect(secondSync.skipped).toEqual([run.id]);
      expect(mock.requests.length).toBe(countBefore);
    } finally {
      await mock.close();
    }
  });
});

describe('Security hardening', () => {
  it('rejects cyclic symlinks inside a hashed directory', () => {
    const dir = makeTmpDir();
    const sub = path.join(dir, 'nested');
    fs.mkdirSync(sub);
    fs.writeFileSync(path.join(sub, 'file.txt'), 'ok');
    fs.symlinkSync(dir, path.join(sub, 'loop'));

    expect(() => digestPath(dir)).toThrow(/Cyclic symlink/i);
  });

  it('rejects symlinks resolving outside the root directory', () => {
    const root = makeTmpDir();
    const outside = makeTmpDir();
    const secretFile = path.join(outside, 'secret.txt');
    fs.writeFileSync(secretFile, 'do-not-read');
    fs.symlinkSync(secretFile, path.join(root, 'escape.txt'));

    expect(() => digestPath(root)).toThrow(/escapes root/i);
  });

  it('rejects malformed digests and path traversal in LocalCas', () => {
    const cas = new LocalCas(makeTmpDir());
    const badDigests = [
      '../etc/passwd',
      'sha256:../etc/passwd',
      'sha256:1234',
      'md5:' + 'a'.repeat(64),
      'sha256:' + 'A'.repeat(64), // uppercase invalid per DIGEST_REGEX
    ];
    for (const d of badDigests) {
      expect(() => assertValidDigest(d)).toThrow(/Invalid content digest/i);
      expect(() => cas.get(d)).toThrow(/Invalid content digest/i);
      expect(() => cas.pathFor(d)).toThrow(/Invalid content digest/i);
    }
  });

  it('scrubs credentials from git remote URLs', () => {
    expect(scrubGitUrl('https://alice:ghp_SuperSecretToken123@github.com/torq/repo.git')).toBe(
      'https://github.com/torq/repo.git',
    );
    expect(scrubGitUrl('https://oauth2_token@gitlab.com/robotics/stack.git')).toBe(
      'https://gitlab.com/robotics/stack.git',
    );
    expect(scrubGitUrl('ssh://git:secret@git.internal/team/bot.git')).toBe(
      'ssh://git.internal/team/bot.git',
    );
    expect(scrubGitUrl('https://github.com/torq/public-repo.git')).toBe(
      'https://github.com/torq/public-repo.git',
    );
  });
});

describe('Robotics readers (MCAP & LeRobot)', () => {
  it('inspects valid MCAP metadata without leaking raw message payloads', () => {
    const dir = makeTmpDir();
    const mcapFile = path.join(dir, 'episode_001.mcap');
    buildMcapFixture(mcapFile);

    const info = inspectMcap(mcapFile);
    expect(info.magic_valid).toBe(true);
    expect(info.format).toBe('mcap');
    expect(info.profile).toBe('ros2');
    expect(info.library).toBe('torq-test-writer');
    expect(info.schemas.map((s) => s.category)).toEqual([
      'kinematics',
      'control',
      'vision',
      'lidar',
      'imu',
    ]);
    expect(info.channels).toHaveLength(3);
    expect(info.channels[0]).toEqual({
      topic: '/joint_states',
      schema: 'sensor_msgs/msg/JointState',
      encoding: 'cdr',
    });
    expect(JSON.stringify(info)).not.toContain('TOP_SECRET_RAW_PAYLOAD_DO_NOT_LEAK');

    // Invalid magic test
    const badFile = path.join(dir, 'not_mcap.mcap');
    fs.writeFileSync(badFile, 'NOT_AN_MCAP_FILE');
    const badInfo = inspectMcap(badFile);
    expect(badInfo.magic_valid).toBe(false);
    expect(badInfo.schemas).toEqual([]);
  });

  it('inspects LeRobot dataset meta/info.json in a single pass', () => {
    const dir = makeTmpDir();
    fs.mkdirSync(path.join(dir, 'meta'), { recursive: true });
    fs.mkdirSync(path.join(dir, 'data'), { recursive: true });
    fs.writeFileSync(
      path.join(dir, 'meta', 'info.json'),
      JSON.stringify({
        robot_type: 'so100',
        fps: 30,
        total_episodes: 50,
        total_frames: 15000,
        features: {
          action: { dtype: 'float32', shape: [6] },
          'observation.state': { dtype: 'float32', shape: [6] },
          'observation.images.top': { dtype: 'video', shape: [480, 640, 3], video: true },
          'observation.images.wrist': { dtype: 'image', shape: [240, 320, 3], video: false },
        },
      }),
    );

    const info = inspectLeRobotDataset(dir);
    expect(info).toEqual({
      format: 'lerobot',
      robot_type: 'so100',
      fps: 30,
      total_episodes: 50,
      total_frames: 15000,
      action_dim: 6,
      state_dim: 6,
      camera_streams: [
        { name: 'observation.images.top', shape: [480, 640, 3], dtype: 'video', video: true },
        { name: 'observation.images.wrist', shape: [240, 320, 3], dtype: 'image', video: false },
      ],
      has_data_dir: true,
    });
  });
});

describe('Ergonomics, telemetry, and CLI', () => {
  it('withRun preserves user exceptions and validates finite metrics', async () => {
    const localDir = path.join(makeTmpDir(), '.torq');
    let capturedRunId = '';

    await expect(
      withRun(
        { project: 'demo', name: 'failing-run', mode: 'local', localDir, captureGit: false },
        async (run) => {
          capturedRunId = run.id;
          expect(() => run.log({ loss: Number.NaN }, 0)).toThrow(RangeError);
          expect(() => run.log({ loss: Number.POSITIVE_INFINITY }, 0)).toThrow(RangeError);
          throw new Error('sensor calibration failed');
        },
      ),
    ).rejects.toThrow('sensor calibration failed');

    const rec = JSON.parse(
      fs.readFileSync(path.join(localDir, 'runs', capturedRunId, 'run.json'), 'utf8'),
    );
    expect(rec.status).toBe('failed');
    expect(rec.failure?.message).toBe('sensor calibration failed');
  });

  it('samples clamped system telemetry and stops cleanly', async () => {
    const m = sampleSystemMetrics();
    expect(m['sys/rss_mb']).toBeGreaterThan(0);
    expect(m['sys/heap_used_mb']).toBeGreaterThan(0);
    expect(m['sys/cpu_load_pct']).toBeGreaterThanOrEqual(0);
    expect(m['sys/cpu_load_pct']).toBeLessThanOrEqual(100);

    const samples: number[] = [];
    const sampler = new SystemTelemetrySampler((_, step) => samples.push(step), 50);
    sampler.start();
    expect(sampler.isRunning()).toBe(true);
    await new Promise((r) => setTimeout(r, 130));
    sampler.stop();
    expect(sampler.isRunning()).toBe(false);
    expect(samples.length).toBeGreaterThanOrEqual(1);
  });

  it('CLI runs, inspect, and sync commands work end-to-end', async () => {
    const root = makeTmpDir();
    const localDir = path.join(root, '.torq');
    const mcapFile = path.join(root, 'clip.mcap');
    buildMcapFixture(mcapFile);

    const sink = new LocalSink(localDir);
    const id = await sink.startRun({
      id: newId('run'),
      project: 'cli-test',
      name: 'demo-cli',
      params: {},
      tags: [],
      createdAt: new Date().toISOString(),
    });
    await sink.finishRun(id, { status: 'succeeded' });

    const outRuns: string[] = [];
    expect(
      await runCli(['runs', '--dir', localDir, '--json'], {
        stdout: (s) => outRuns.push(s),
        stderr: () => {},
      }),
    ).toBe(0);
    const listed = JSON.parse(outRuns.join('\n')) as Array<{ id: string }>;
    expect(listed).toHaveLength(1);
    expect(listed[0].id).toBe(id);

    const outInspect: string[] = [];
    expect(
      await runCli(['inspect', mcapFile, '--json'], {
        stdout: (s) => outInspect.push(s),
        stderr: () => {},
      }),
    ).toBe(0);
    const inspected = JSON.parse(outInspect.join('\n'));
    expect(inspected.digest).toMatch(/^sha256:[0-9a-f]{64}$/);
    expect(inspected.inspection.format).toBe('mcap');
    expect(inspected.inspection.magic_valid).toBe(true);

    const mock = await startMockServer();
    try {
      const outSync: string[] = [];
      expect(
        await runCli(['sync', '--dir', localDir, '--url', mock.url, '--json'], {
          stdout: (s) => outSync.push(s),
          stderr: () => {},
        }),
      ).toBe(0);
      const report = JSON.parse(outSync.join('\n'));
      expect(report.synced).toHaveLength(1);
    } finally {
      await mock.close();
    }
  });

  it('uses PUT for summary, drops non-retryable 400 batches without stalling, and validates client inputs (H2, M4)', async () => {
    const receivedMetrics: number[] = [];
    let finishedCalled = false;
    let summaryMethod = '';
    const mock = await startMockServer((req, res) => {
      if (req.url.endsWith('/summary')) {
        summaryMethod = req.method;
        res.writeHead(req.method === 'PUT' ? 200 : 405, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: req.method === 'PUT' }));
        return true;
      }
      if (req.method === 'POST' && req.url.endsWith('/metrics')) {
        const pts = (req.body as { points: Array<{ key: string; step: number }> }).points;
        if (pts.some((p) => p.key === 'bad_batch')) {
          res.writeHead(400, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { code: 'VALIDATION_ERROR', message: 'rejected' } }));
          return true;
        }
        receivedMetrics.push(...pts.map((p) => p.step));
        res.writeHead(202, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return true;
      }
      if (req.method === 'POST' && req.url.endsWith('/finish')) {
        finishedCalled = true;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return true;
      }
      return false;
    });

    try {
      const run = await startRun({
        project: 'cloud-checks',
        name: 'put-and-4xx',
        mode: 'cloud',
        serverUrl: mock.url,
        captureGit: false,
        cloudOptions: { batchSize: 1, flushIntervalMs: 60_000, maxRetries: 1, retryBaseMs: 5 },
      });

      // Client-side validation catches empty event message & oversized metric key
      expect(() => run.event('')).toThrow(RangeError);
      expect(() => run.log({ ['k'.repeat(129)]: 1.0 }, 0)).toThrow(RangeError);

      // Enqueue a batch the server rejects with 400 followed by a valid batch
      run.log({ bad_batch: 1.0 }, 0);
      run.log({ good_metric: 2.0 }, 1);
      await run.summary({ acc: 0.96 });
      await run.finish();

      expect(summaryMethod).toBe('PUT');
      expect(receivedMetrics).toEqual([1]);
      expect(finishedCalled).toBe(true);
    } finally {
      await mock.close();
    }
  });

  it('syncs >maxBufferSize metric points without loss and marks crashed local runs as failed (M7, M8)', async () => {
    const root = makeTmpDir();
    const localDir = path.join(root, '.torq');
    const sink = new LocalSink(localDir);

    // 1. Crashed run (never finished -> stays "running" in run.json) with 120 metric points
    const crashedId = await sink.startRun({
      id: newId('run'),
      project: 'sync-big',
      name: 'crashed-large',
      params: {},
      tags: [],
      createdAt: new Date().toISOString(),
    });
    const pts = Array.from({ length: 120 }, (_, i) => ({
      key: 'torque',
      step: i,
      value: i * 0.5,
      t: new Date().toISOString(),
    }));
    await sink.logMetrics(crashedId, pts);
    await sink.close();

    let totalPointsReceived = 0;
    let finishPayload: Record<string, unknown> | null = null;
    const mock = await startMockServer((req, res) => {
      if (req.method === 'POST' && req.url.endsWith('/metrics')) {
        totalPointsReceived += (req.body as { points: unknown[] }).points.length;
        res.writeHead(202, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return true;
      }
      if (req.method === 'POST' && req.url.endsWith('/finish')) {
        finishPayload = req.body as Record<string, unknown>;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return true;
      }
      return false;
    });

    try {
      const report = await syncLocalRuns(localDir, {
        serverUrl: mock.url,
        batchSize: 25,
        maxBufferSize: 40, // smaller than 120 points to verify per-chunk flushing!
      });
      expect(report.synced).toHaveLength(1);
      expect(totalPointsReceived).toBe(120);
      expect(finishPayload).not.toBeNull();
      expect((finishPayload as unknown as { status: string }).status).toBe('failed');
    } finally {
      await mock.close();
    }
  });
});
