import { execFileSync } from 'node:child_process';
import {
  newId,
  type CodeRef,
  type FailureKind,
  type MetricPoint,
  type Sensitivity,
} from './schema.js';
import { digestPath } from './cas.js';
import {
  CloudSink,
  HybridSink,
  LocalSink,
  type CloudSinkOptions,
  type RunSink,
} from './sinks.js';
import { SystemTelemetrySampler } from './telemetry.js';

export * from './cas.js';
export * from './readers.js';
export * from './schema.js';
export * from './sinks.js';
export * from './telemetry.js';

export type TorqMode = 'local' | 'cloud' | 'hybrid';

export interface StartRunOptions {
  project: string;
  name: string;
  mode?: TorqMode;
  localDir?: string;
  serverUrl?: string;
  apiKey?: string;
  devUserId?: string;
  devWorkspaceId?: string;
  params?: Record<string, unknown>;
  tags?: string[];
  notes?: string;
  telemetry?: boolean | { intervalMs?: number };
  captureGit?: boolean;
  cloudOptions?: Partial<CloudSinkOptions>;
  sink?: RunSink;
}

export interface LogArtifactOptions {
  role: string;
  kind: string;
  name: string;
  sensitivity?: Sensitivity;
  metadata?: Record<string, unknown>;
}

export interface FinishRunOptions {
  status?: 'succeeded' | 'failed' | 'cancelled';
  summary?: Record<string, number>;
  failure?: { kind: FailureKind; message: string } | null;
}

export function scrubGitUrl(rawUrl: string): string {
  const trimmed = rawUrl.trim();
  if (!trimmed) return trimmed;
  try {
    const parsed = new URL(trimmed);
    if (parsed.username || parsed.password) {
      parsed.username = '';
      parsed.password = '';
      return parsed.toString().replace(/\/$/, trimmed.endsWith('/') ? '/' : '');
    }
    return trimmed;
  } catch {
    return trimmed.replace(/([a-z][a-z0-9+.-]*:\/\/)([^/@\s]+)@/gi, '$1');
  }
}

export function captureCodeRef(cwd?: string): CodeRef | null {
  const execOpts = {
    cwd,
    timeout: 2000,
    encoding: 'utf8' as const,
    stdio: ['ignore', 'pipe', 'ignore'] as ['ignore', 'pipe', 'ignore'],
  };
  try {
    const commit = execFileSync('git', ['rev-parse', 'HEAD'], execOpts).trim();
    let repo: string | null = null;
    try {
      const rawRemote = execFileSync('git', ['remote', 'get-url', 'origin'], execOpts).trim();
      repo = rawRemote ? scrubGitUrl(rawRemote) : null;
    } catch {
      repo = null;
    }
    let dirty = false;
    try {
      const status = execFileSync('git', ['status', '--porcelain'], execOpts);
      dirty = status.trim().length > 0;
    } catch {
      dirty = false;
    }
    return { repo, commit: commit || null, dirty, diff_digest: null };
  } catch {
    return null;
  }
}

function validateFiniteMetrics(metrics: Record<string, number>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [key, value] of Object.entries(metrics)) {
    if (!key || key.length > 128) {
      throw new RangeError(`Metric key must be 1..128 characters (got length ${key.length})`);
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new RangeError(`Metric "${key}" must be a finite number (got ${String(value)})`);
    }
    out[key] = value;
  }
  return out;
}

export class TorqRun {
  private nextStep = 0;
  private finished = false;
  private sampler: SystemTelemetrySampler | null = null;

  constructor(
    readonly id: string,
    readonly project: string,
    readonly name: string,
    readonly mode: TorqMode,
    private readonly sink: RunSink,
    telemetry?: boolean | { intervalMs?: number },
  ) {
    if (telemetry) {
      const intervalMs = typeof telemetry === 'object' ? (telemetry.intervalMs ?? 5000) : 5000;
      this.sampler = new SystemTelemetrySampler((sysMetrics, step) => {
        this.log(sysMetrics, step);
      }, intervalMs);
      this.sampler.start();
    }
  }

  log(metrics: Record<string, number>, step?: number): void {
    const validated = validateFiniteMetrics(metrics);
    const resolvedStep = step ?? this.nextStep++;
    if (!Number.isInteger(resolvedStep) || resolvedStep < 0) {
      throw new RangeError(`Step must be a non-negative integer (got ${String(resolvedStep)})`);
    }
    if (step !== undefined && step >= this.nextStep) {
      this.nextStep = step + 1;
    }
    const t = new Date().toISOString();
    const points: MetricPoint[] = Object.entries(validated).map(([key, value]) => ({
      key,
      step: resolvedStep,
      value,
      t,
    }));
    if (points.length > 0) {
      void this.sink.logMetrics(this.id, points);
    }
  }

  event(
    message: string,
    level: 'debug' | 'info' | 'warn' | 'error' = 'info',
    data: Record<string, unknown> = {},
  ): void {
    if (typeof message !== 'string' || message.length === 0) {
      throw new RangeError('Event message must be a non-empty string');
    }
    const clamped = message.length > 8192 ? message.slice(0, 8192) : message;
    void this.sink.logEvents(this.id, [
      { level, message: clamped, data, t: new Date().toISOString() },
    ]);
  }

  async summary(metrics: Record<string, number>): Promise<void> {
    const validated = validateFiniteMetrics(metrics);
    await this.sink.setSummary(this.id, validated);
  }

  async logArtifact(
    fileOrDirPath: string,
    options: LogArtifactOptions,
  ): Promise<{ id: string; digest: string; sizeBytes: number }> {
    const info = digestPath(fileOrDirPath);
    const id = await this.sink.attachArtifact(this.id, {
      role: options.role,
      kind: options.kind,
      name: options.name,
      digest: info.digest,
      size_bytes: info.sizeBytes,
      sensitivity: options.sensitivity ?? 'internal',
      metadata: options.metadata ?? {},
      localPath: fileOrDirPath,
    });
    return { id, digest: info.digest, sizeBytes: info.sizeBytes };
  }

  async flush(): Promise<void> {
    await this.sink.flush();
  }

  async finish(options: FinishRunOptions = {}): Promise<void> {
    if (this.finished) return;
    this.finished = true;
    this.sampler?.stop();
    const summary = options.summary ? validateFiniteMetrics(options.summary) : undefined;
    try {
      await this.sink.finishRun(this.id, {
        status: options.status ?? 'succeeded',
        summary,
        failure: options.failure ?? null,
      });
    } finally {
      try {
        await this.sink.flush();
      } finally {
        await this.sink.close();
      }
    }
  }

  get isFinished(): boolean {
    return this.finished;
  }
}

function createSinkForOptions(options: StartRunOptions, mode: TorqMode): RunSink {
  if (options.sink) return options.sink;
  const localDir = options.localDir ?? process.env.TORQ_LOCAL_DIR ?? '.torq';
  const cloudOpts: CloudSinkOptions = {
    serverUrl: options.serverUrl ?? process.env.TORQ_URL ?? 'http://localhost:8000',
    apiKey: options.apiKey ?? process.env.TORQ_API_KEY,
    devUserId: options.devUserId,
    devWorkspaceId: options.devWorkspaceId,
    ...options.cloudOptions,
  };
  if (mode === 'local') return new LocalSink(localDir);
  if (mode === 'cloud') return new CloudSink(cloudOpts);
  return new HybridSink(localDir, cloudOpts);
}

export async function startRun(options: StartRunOptions): Promise<TorqRun> {
  const mode: TorqMode = options.mode ?? 'local';
  const sink = createSinkForOptions(options, mode);
  const code = options.captureGit === false ? null : captureCodeRef();
  const runId = await sink.startRun({
    id: newId('run'),
    project: options.project,
    name: options.name,
    params: options.params ?? {},
    tags: options.tags ?? [],
    notes: options.notes ?? '',
    code,
    environment: { plugins: { sdk: '@torq-robotics/sdk' } },
    createdAt: new Date().toISOString(),
  });
  return new TorqRun(runId, options.project, options.name, mode, sink, options.telemetry);
}

export async function withRun<T>(
  options: StartRunOptions,
  fn: (run: TorqRun) => Promise<T> | T,
): Promise<T> {
  const run = await startRun(options);
  let failed = false;
  let userError: unknown;
  try {
    return await fn(run);
  } catch (err) {
    failed = true;
    userError = err;
    throw err;
  } finally {
    if (!run.isFinished) {
      if (failed) {
        const message = userError instanceof Error ? userError.message : String(userError);
        try {
          await run.finish({
            status: 'failed',
            failure: { kind: 'recipe_error', message: message.slice(0, 4096) },
          });
        } catch {
          // Never mask the user's exception.
        }
      } else {
        await run.finish({ status: 'succeeded' });
      }
    }
  }
}
