import { randomBytes } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  newId,
  type CodeRef,
  type EnvironmentRef,
  type FailureKind,
  type MetricPoint,
  type RunEventCreate,
  type Sensitivity,
} from './schema.js';
import { LocalCas } from './cas.js';

export interface SinkRunInit {
  id: string;
  project: string;
  name: string;
  params: Record<string, unknown>;
  tags: string[];
  notes?: string;
  code?: CodeRef | null;
  environment?: Partial<EnvironmentRef>;
  createdAt: string;
}

export interface SinkArtifactInput {
  id?: string;
  role: string;
  kind: string;
  name: string;
  digest: string;
  size_bytes: number | null;
  sensitivity?: Sensitivity;
  metadata?: Record<string, unknown>;
  localPath?: string;
  casPath?: string;
}

export interface SinkFinishInput {
  status: 'succeeded' | 'failed' | 'cancelled';
  summary?: Record<string, number>;
  failure?: { kind: FailureKind; message: string } | null;
  endedAt?: string;
}

export interface LocalRunRecord {
  id: string;
  project: string;
  name: string;
  status: string;
  params: Record<string, unknown>;
  tags: string[];
  notes: string;
  code: CodeRef | null;
  environment: Partial<EnvironmentRef>;
  summary: Record<string, number>;
  failure: { kind: FailureKind; message: string } | null;
  created_at: string;
  started_at: string;
  ended_at: string | null;
}

export interface LocalArtifactRecord {
  id: string;
  role: string;
  kind: string;
  name: string;
  digest: string;
  size_bytes: number | null;
  sensitivity: Sensitivity;
  metadata: Record<string, unknown>;
  cas_path: string | null;
  created_at: string;
}

export interface RunSink {
  startRun(init: SinkRunInit): Promise<string>;
  logMetrics(runId: string, points: MetricPoint[]): void | Promise<void>;
  logEvents(runId: string, events: RunEventCreate[]): void | Promise<void>;
  setSummary(runId: string, summary: Record<string, number>): void | Promise<void>;
  attachArtifact(runId: string, artifact: SinkArtifactInput): Promise<string>;
  finishRun(runId: string, finish: SinkFinishInput): Promise<void>;
  flush(): Promise<void>;
  close(): Promise<void>;
}

function atomicWriteJson(filePath: string, value: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = `${filePath}.${process.pid}.${randomBytes(4).toString('hex')}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(value, null, 2), 'utf8');
  fs.renameSync(tmp, filePath);
}

function assertSafeRunId(runId: string): void {
  if (!runId || runId === '.' || runId === '..' || /[/\\]/.test(runId)) {
    throw new Error(`Unsafe run id: ${runId}`);
  }
}

export class LocalSink implements RunSink {
  readonly baseDir: string;
  readonly runsDir: string;
  readonly cas: LocalCas;

  constructor(baseDir = '.torq') {
    this.baseDir = path.resolve(baseDir);
    this.runsDir = path.join(this.baseDir, 'runs');
    this.cas = new LocalCas(path.join(this.baseDir, 'cas'));
  }

  runDir(runId: string): string {
    assertSafeRunId(runId);
    const resolved = path.resolve(this.runsDir, runId);
    const rel = path.relative(this.runsDir, resolved);
    if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
      throw new Error(`Run directory escapes baseDir: ${runId}`);
    }
    return resolved;
  }

  async startRun(init: SinkRunInit): Promise<string> {
    const dir = this.runDir(init.id);
    fs.mkdirSync(dir, { recursive: true });
    const record: LocalRunRecord = {
      id: init.id,
      project: init.project,
      name: init.name,
      status: 'running',
      params: init.params,
      tags: init.tags,
      notes: init.notes ?? '',
      code: init.code ?? null,
      environment: init.environment ?? {},
      summary: {},
      failure: null,
      created_at: init.createdAt,
      started_at: init.createdAt,
      ended_at: null,
    };
    atomicWriteJson(path.join(dir, 'run.json'), record);
    const artFile = path.join(dir, 'artifacts.json');
    if (!fs.existsSync(artFile)) atomicWriteJson(artFile, []);
    return init.id;
  }

  logMetrics(runId: string, points: MetricPoint[]): void {
    if (points.length === 0) return;
    const file = path.join(this.runDir(runId), 'metrics.jsonl');
    const payload = points.map((p) => JSON.stringify(p)).join('\n') + '\n';
    fs.appendFileSync(file, payload, 'utf8');
  }

  logEvents(runId: string, events: RunEventCreate[]): void {
    if (events.length === 0) return;
    const file = path.join(this.runDir(runId), 'events.jsonl');
    const payload = events.map((e) => JSON.stringify(e)).join('\n') + '\n';
    fs.appendFileSync(file, payload, 'utf8');
  }

  setSummary(runId: string, summary: Record<string, number>): void {
    const file = path.join(this.runDir(runId), 'run.json');
    const record = JSON.parse(fs.readFileSync(file, 'utf8')) as LocalRunRecord;
    record.summary = { ...record.summary, ...summary };
    atomicWriteJson(file, record);
  }

  async attachArtifact(runId: string, artifact: SinkArtifactInput): Promise<string> {
    const dir = this.runDir(runId);
    const id = artifact.id ?? newId('art');
    let casPath = artifact.casPath ?? null;
    if (artifact.localPath && !casPath) {
      casPath = this.cas.put(artifact.localPath).path;
    }
    const artFile = path.join(dir, 'artifacts.json');
    const list: LocalArtifactRecord[] = fs.existsSync(artFile)
      ? (JSON.parse(fs.readFileSync(artFile, 'utf8')) as LocalArtifactRecord[])
      : [];
    list.push({
      id,
      role: artifact.role,
      kind: artifact.kind,
      name: artifact.name,
      digest: artifact.digest,
      size_bytes: artifact.size_bytes,
      sensitivity: artifact.sensitivity ?? 'internal',
      metadata: artifact.metadata ?? {},
      cas_path: casPath,
      created_at: new Date().toISOString(),
    });
    atomicWriteJson(artFile, list);
    return id;
  }

  async finishRun(runId: string, finish: SinkFinishInput): Promise<void> {
    const file = path.join(this.runDir(runId), 'run.json');
    const record = JSON.parse(fs.readFileSync(file, 'utf8')) as LocalRunRecord;
    record.status = finish.status;
    if (finish.summary) record.summary = { ...record.summary, ...finish.summary };
    if (finish.failure !== undefined) record.failure = finish.failure;
    record.ended_at = finish.endedAt ?? new Date().toISOString();
    atomicWriteJson(file, record);
  }

  async flush(): Promise<void> {}
  async close(): Promise<void> {}
}

export interface CloudSinkOptions {
  serverUrl: string;
  apiKey?: string;
  devUserId?: string;
  devWorkspaceId?: string;
  batchSize?: number;
  flushIntervalMs?: number;
  maxBufferSize?: number;
  maxRetries?: number;
  retryBaseMs?: number;
  fetchImpl?: typeof fetch;
}

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export class CloudSink implements RunSink {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly devUserId?: string;
  private readonly devWorkspaceId?: string;
  private readonly batchSize: number;
  private readonly maxBufferSize: number;
  private readonly maxRetries: number;
  private readonly retryBaseMs: number;
  private readonly fetchFn: typeof fetch;
  private readonly projectIds = new Map<string, string>();
  private readonly runProjectIds = new Map<string, string>();
  private metricQueue: Array<{ runId: string; point: MetricPoint }> = [];
  private eventQueue: Array<{ runId: string; event: RunEventCreate }> = [];
  private timer: ReturnType<typeof setInterval> | null = null;
  private flushChain: Promise<void> = Promise.resolve();
  private closed = false;

  constructor(options: CloudSinkOptions) {
    this.baseUrl = options.serverUrl.replace(/\/+$/, '');
    this.apiKey = options.apiKey ?? process.env.TORQ_API_KEY;
    this.devUserId = options.devUserId ?? process.env.TORQ_DEV_USER;
    this.devWorkspaceId = options.devWorkspaceId ?? process.env.TORQ_DEV_WORKSPACE;
    this.batchSize = Math.max(1, options.batchSize ?? 200);
    this.maxBufferSize = Math.max(1, options.maxBufferSize ?? 50_000);
    this.maxRetries = Math.max(0, options.maxRetries ?? 3);
    this.retryBaseMs = Math.max(5, options.retryBaseMs ?? 150);
    this.fetchFn = options.fetchImpl ?? globalThis.fetch;

    const flushMs = Math.max(50, options.flushIntervalMs ?? 1000);
    this.timer = setInterval(() => {
      if (this.metricQueue.length > 0 || this.eventQueue.length > 0) {
        void this.flush().catch(() => {});
      }
    }, flushMs);
    this.timer.unref();
  }

  private headers(): Record<string, string> {
    const h: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.apiKey) h.Authorization = `Bearer ${this.apiKey}`;
    if (this.devUserId) h['X-Torq-User'] = this.devUserId;
    if (this.devWorkspaceId) h['X-Torq-Workspace'] = this.devWorkspaceId;
    return h;
  }

  private async request<T>(method: string, route: string, body?: unknown): Promise<T> {
    let lastErr: unknown;
    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      try {
        const resp = await this.fetchFn(`${this.baseUrl}${route}`, {
          method,
          headers: this.headers(),
          body: body !== undefined ? JSON.stringify(body) : undefined,
        });
        if (resp.ok) {
          if (resp.status === 204) return undefined as T;
          return (await resp.json()) as T;
        }
        const text = await resp.text().catch(() => resp.statusText);
        const err = new HttpError(resp.status, `HTTP ${resp.status} on ${method} ${route}: ${text}`);
        if ((resp.status === 429 || resp.status >= 500) && attempt < this.maxRetries) {
          lastErr = err;
        } else {
          throw err;
        }
      } catch (err) {
        if (err instanceof HttpError && err.status < 500 && err.status !== 429) throw err;
        lastErr = err;
        if (attempt >= this.maxRetries) throw err;
      }
      const delay = this.retryBaseMs * 2 ** attempt + Math.random() * this.retryBaseMs;
      await new Promise((r) => setTimeout(r, delay));
    }
    throw lastErr;
  }

  private async ensureProject(project: string): Promise<string> {
    if (project.startsWith('prj_')) return project;
    const cached = this.projectIds.get(project);
    if (cached) return cached;

    try {
      const list = await this.request<{ items?: Array<{ id: string; name: string }> } | Array<{ id: string; name: string }>>(
        'GET',
        '/v1/projects',
      );
      const items = Array.isArray(list) ? list : (list.items ?? []);
      const existing = items.find((p) => p.name === project);
      if (existing) {
        this.projectIds.set(project, existing.id);
        return existing.id;
      }
    } catch {
      // Fall through to POST /v1/projects
    }

    try {
      const created = await this.request<{ id: string }>('POST', '/v1/projects', {
        name: project,
        description: '',
      });
      this.projectIds.set(project, created.id);
      return created.id;
    } catch (err) {
      if (err instanceof HttpError && err.status === 409) {
        const list = await this.request<{ items?: Array<{ id: string; name: string }> } | Array<{ id: string; name: string }>>(
          'GET',
          '/v1/projects',
        );
        const items = Array.isArray(list) ? list : (list.items ?? []);
        const existing = items.find((p) => p.name === project);
        if (existing) {
          this.projectIds.set(project, existing.id);
          return existing.id;
        }
      }
      throw err;
    }
  }

  async startRun(init: SinkRunInit): Promise<string> {
    const projectId = await this.ensureProject(init.project);
    const created = await this.request<{ id: string }>('POST', '/v1/runs', {
      project_id: projectId,
      name: init.name,
      mode: 'tracked',
      params: init.params,
      tags: init.tags,
      notes: init.notes ?? '',
      code: init.code ?? null,
      environment: init.environment ?? {},
    });
    this.runProjectIds.set(created.id, projectId);
    return created.id;
  }

  logMetrics(runId: string, points: MetricPoint[]): void {
    for (const point of points) {
      this.metricQueue.push({ runId, point });
    }
    if (this.metricQueue.length > this.maxBufferSize) {
      this.metricQueue.splice(0, this.metricQueue.length - this.maxBufferSize);
    }
    if (!this.closed && this.metricQueue.length >= this.batchSize) {
      void this.flush().catch(() => {});
    }
  }

  logEvents(runId: string, events: RunEventCreate[]): void {
    for (const event of events) {
      this.eventQueue.push({ runId, event });
    }
    if (this.eventQueue.length > this.maxBufferSize) {
      this.eventQueue.splice(0, this.eventQueue.length - this.maxBufferSize);
    }
    if (!this.closed && this.eventQueue.length >= this.batchSize) {
      void this.flush().catch(() => {});
    }
  }

  private isRetryableError(err: unknown): boolean {
    if (err instanceof HttpError) {
      return err.status === 408 || err.status === 429 || err.status >= 500;
    }
    return true;
  }

  async setSummary(runId: string, summary: Record<string, number>): Promise<void> {
    await this.request('PUT', `/v1/runs/${runId}/summary`, { summary });
  }

  async attachArtifact(runId: string, artifact: SinkArtifactInput): Promise<string> {
    const projectId = this.runProjectIds.get(runId);
    if (!projectId) throw new Error(`Unknown cloud run for artifact attach: ${runId}`);
    const created = await this.request<{ id: string }>('POST', '/v1/artifacts', {
      project_id: projectId,
      kind: artifact.kind,
      name: artifact.name,
      digest: artifact.digest,
      size_bytes: artifact.size_bytes,
      sensitivity: artifact.sensitivity ?? 'internal',
      metadata: artifact.metadata ?? {},
    });
    await this.request('POST', `/v1/runs/${runId}/outputs`, {
      role: artifact.role,
      artifact_id: created.id,
    });
    return created.id;
  }

  async finishRun(runId: string, finish: SinkFinishInput): Promise<void> {
    await this.flush();
    await this.request('POST', `/v1/runs/${runId}/finish`, {
      status: finish.status,
      summary: finish.summary ?? {},
      failure: finish.failure ?? null,
    });
  }

  private async drainOnce(): Promise<void> {
    while (this.metricQueue.length > 0) {
      const batch = this.metricQueue.splice(0, this.batchSize);
      const byRun = new Map<string, MetricPoint[]>();
      for (const item of batch) {
        const arr = byRun.get(item.runId) ?? [];
        arr.push(item.point);
        byRun.set(item.runId, arr);
      }
      const entries = [...byRun.entries()];
      for (let i = 0; i < entries.length; i++) {
        const [runId, points] = entries[i];
        try {
          await this.request('POST', `/v1/runs/${runId}/metrics`, { points });
        } catch (err) {
          if (this.isRetryableError(err)) {
            const remaining = entries.slice(i).flatMap(([r, pts]) => pts.map((point) => ({ runId: r, point })));
            this.metricQueue.unshift(...remaining);
            if (this.metricQueue.length > this.maxBufferSize) {
              this.metricQueue.splice(this.maxBufferSize);
            }
            throw err;
          }
          // Non-retryable 4xx: drop rejected batch so subsequent valid batches & finishRun succeed
          console.warn(
            `[torq] Dropping rejected metrics batch (${points.length} pts) for ${runId}: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
      }
    }

    while (this.eventQueue.length > 0) {
      const batch = this.eventQueue.splice(0, this.batchSize);
      const byRun = new Map<string, RunEventCreate[]>();
      for (const item of batch) {
        const arr = byRun.get(item.runId) ?? [];
        arr.push(item.event);
        byRun.set(item.runId, arr);
      }
      const entries = [...byRun.entries()];
      for (let i = 0; i < entries.length; i++) {
        const [runId, events] = entries[i];
        try {
          await this.request('POST', `/v1/runs/${runId}/events`, { events });
        } catch (err) {
          if (this.isRetryableError(err)) {
            const remaining = entries.slice(i).flatMap(([r, evs]) => evs.map((event) => ({ runId: r, event })));
            this.eventQueue.unshift(...remaining);
            if (this.eventQueue.length > this.maxBufferSize) {
              this.eventQueue.splice(this.maxBufferSize);
            }
            throw err;
          }
          // Non-retryable 4xx: drop rejected batch so subsequent valid batches & finishRun succeed
          console.warn(
            `[torq] Dropping rejected events batch (${events.length} events) for ${runId}: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
      }
    }
  }

  flush(): Promise<void> {
    const next = this.flushChain.then(() => this.drainOnce());
    this.flushChain = next.catch(() => {});
    return next;
  }

  async close(): Promise<void> {
    this.closed = true;
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    await this.flush();
  }

  get pendingCount(): number {
    return this.metricQueue.length + this.eventQueue.length;
  }
}

export class HybridSink implements RunSink {
  readonly local: LocalSink;
  readonly cloud: CloudSink;
  private readonly remoteRunIds = new Map<string, string>();
  private readonly degradedRuns = new Set<string>();
  lastCloudError: Error | null = null;

  constructor(localDir: string, cloudOptions: CloudSinkOptions) {
    this.local = new LocalSink(localDir);
    this.cloud = new CloudSink(cloudOptions);
  }

  private recordCloudFailure(localRunId: string, err: unknown): void {
    this.degradedRuns.add(localRunId);
    this.lastCloudError = err instanceof Error ? err : new Error(String(err));
  }

  async startRun(init: SinkRunInit): Promise<string> {
    const localId = await this.local.startRun(init);
    try {
      const remoteId = await this.cloud.startRun(init);
      this.remoteRunIds.set(localId, remoteId);
    } catch (err) {
      this.recordCloudFailure(localId, err);
    }
    return localId;
  }

  logMetrics(runId: string, points: MetricPoint[]): void {
    this.local.logMetrics(runId, points);
    const remoteId = this.remoteRunIds.get(runId);
    if (remoteId) this.cloud.logMetrics(remoteId, points);
  }

  logEvents(runId: string, events: RunEventCreate[]): void {
    this.local.logEvents(runId, events);
    const remoteId = this.remoteRunIds.get(runId);
    if (remoteId) this.cloud.logEvents(remoteId, events);
  }

  async setSummary(runId: string, summary: Record<string, number>): Promise<void> {
    this.local.setSummary(runId, summary);
    const remoteId = this.remoteRunIds.get(runId);
    if (!remoteId) return;
    try {
      await this.cloud.setSummary(remoteId, summary);
    } catch (err) {
      this.recordCloudFailure(runId, err);
    }
  }

  async attachArtifact(runId: string, artifact: SinkArtifactInput): Promise<string> {
    const localArtId = await this.local.attachArtifact(runId, artifact);
    const remoteId = this.remoteRunIds.get(runId);
    if (remoteId) {
      try {
        await this.cloud.attachArtifact(remoteId, artifact);
      } catch (err) {
        this.recordCloudFailure(runId, err);
      }
    }
    return localArtId;
  }

  async finishRun(runId: string, finish: SinkFinishInput): Promise<void> {
    await this.local.finishRun(runId, finish);
    const remoteId = this.remoteRunIds.get(runId);
    if (!remoteId) return;
    try {
      await this.cloud.finishRun(remoteId, finish);
      if (!this.degradedRuns.has(runId)) {
        atomicWriteJson(path.join(this.local.runDir(runId), '.synced.json'), {
          synced_at: new Date().toISOString(),
          local_run_id: runId,
          remote_run_id: remoteId,
        });
      }
    } catch (err) {
      this.recordCloudFailure(runId, err);
    }
  }

  async flush(): Promise<void> {
    await this.local.flush();
    try {
      await this.cloud.flush();
    } catch (err) {
      this.lastCloudError = err instanceof Error ? err : new Error(String(err));
    }
  }

  async close(): Promise<void> {
    await this.local.close();
    try {
      await this.cloud.close();
    } catch (err) {
      this.lastCloudError = err instanceof Error ? err : new Error(String(err));
    }
  }
}

export interface SyncReport {
  synced: Array<{ localRunId: string; remoteRunId: string; name: string }>;
  skipped: string[];
  failed: Array<{ localRunId: string; error: string }>;
}

function readJsonLines<T>(filePath: string): T[] {
  if (!fs.existsSync(filePath)) return [];
  return fs
    .readFileSync(filePath, 'utf8')
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as T);
}

export async function syncLocalRuns(
  localDir: string,
  cloudOptions: CloudSinkOptions,
): Promise<SyncReport> {
  const runsDir = path.join(path.resolve(localDir), 'runs');
  const report: SyncReport = { synced: [], skipped: [], failed: [] };
  if (!fs.existsSync(runsDir)) return report;

  const cloud = new CloudSink(cloudOptions);
  try {
    const entries = fs.readdirSync(runsDir).sort();
    for (const entry of entries) {
      const dir = path.join(runsDir, entry);
      if (!fs.statSync(dir).isDirectory()) continue;
      const runFile = path.join(dir, 'run.json');
      if (!fs.existsSync(runFile)) continue;

      const markerFile = path.join(dir, '.synced.json');
      if (fs.existsSync(markerFile)) {
        report.skipped.push(entry);
        continue;
      }

      try {
        const rec = JSON.parse(fs.readFileSync(runFile, 'utf8')) as LocalRunRecord;
        const remoteRunId = await cloud.startRun({
          id: rec.id,
          project: rec.project,
          name: rec.name,
          params: rec.params ?? {},
          tags: rec.tags ?? [],
          notes: rec.notes ?? '',
          code: rec.code ?? null,
          environment: rec.environment ?? {},
          createdAt: rec.created_at,
        });

        const artFile = path.join(dir, 'artifacts.json');
        if (fs.existsSync(artFile)) {
          const arts = JSON.parse(fs.readFileSync(artFile, 'utf8')) as LocalArtifactRecord[];
          for (const art of arts) {
            await cloud.attachArtifact(remoteRunId, {
              role: art.role,
              kind: art.kind,
              name: art.name,
              digest: art.digest,
              size_bytes: art.size_bytes,
              sensitivity: art.sensitivity,
              metadata: art.metadata,
            });
          }
        }

        // Stream & flush metrics and events in bounded chunks so large runs (>50k points)
        // never overflow the ring buffer or silently drop points.
        const chunkSize = Math.min(5000, Math.max(1, cloudOptions.batchSize ?? 5000));
        const metrics = readJsonLines<MetricPoint>(path.join(dir, 'metrics.jsonl'));
        for (let i = 0; i < metrics.length; i += chunkSize) {
          cloud.logMetrics(remoteRunId, metrics.slice(i, i + chunkSize));
          await cloud.flush();
        }

        const events = readJsonLines<RunEventCreate>(path.join(dir, 'events.jsonl'));
        for (let i = 0; i < events.length; i += Math.min(1000, chunkSize)) {
          cloud.logEvents(remoteRunId, events.slice(i, i + Math.min(1000, chunkSize)));
          await cloud.flush();
        }

        if (rec.status === 'succeeded' || rec.status === 'failed' || rec.status === 'cancelled') {
          await cloud.finishRun(remoteRunId, {
            status: rec.status,
            summary: rec.summary ?? {},
            failure: rec.failure ?? null,
            endedAt: rec.ended_at ?? undefined,
          });
        } else {
          // A local run still marked "running" crashed or was killed before finishing cleanly.
          if (rec.summary && Object.keys(rec.summary).length > 0) {
            await cloud.setSummary(remoteRunId, rec.summary);
          }
          await cloud.finishRun(remoteRunId, {
            status: 'failed',
            summary: rec.summary ?? {},
            failure: rec.failure ?? {
              kind: 'infra_error',
              message: `Local run had non-terminal status "${rec.status}" when synced`,
            },
            endedAt: rec.ended_at ?? new Date().toISOString(),
          });
        }

        atomicWriteJson(markerFile, {
          synced_at: new Date().toISOString(),
          server_url: cloudOptions.serverUrl,
          local_run_id: rec.id,
          remote_run_id: remoteRunId,
        });
        report.synced.push({ localRunId: rec.id, remoteRunId, name: rec.name });
      } catch (err) {
        report.failed.push({
          localRunId: entry,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
  } finally {
    await cloud.close().catch(() => {});
  }
  return report;
}
