import os from 'node:os';

export interface SystemMetrics {
  'sys/rss_mb': number;
  'sys/heap_used_mb': number;
  'sys/cpu_load_1m': number;
  'sys/cpu_load_pct': number;
  [key: string]: number;
}

export function sampleSystemMetrics(): SystemMetrics {
  const mem = process.memoryUsage();
  const cpuCount = Math.max(1, os.cpus().length);
  const load1m = os.loadavg()[0] ?? 0;
  const rawPct = (load1m / cpuCount) * 100;
  const cpuLoadPct = Math.min(100, Math.max(0, Number.isFinite(rawPct) ? rawPct : 0));

  return {
    'sys/rss_mb': Number((mem.rss / (1024 * 1024)).toFixed(2)),
    'sys/heap_used_mb': Number((mem.heapUsed / (1024 * 1024)).toFixed(2)),
    'sys/cpu_load_1m': Number((Number.isFinite(load1m) ? load1m : 0).toFixed(3)),
    'sys/cpu_load_pct': Number(cpuLoadPct.toFixed(2)),
  };
}

export class SystemTelemetrySampler {
  private timer: ReturnType<typeof setInterval> | null = null;
  private step = 0;

  constructor(
    private readonly onSample: (metrics: SystemMetrics, step: number) => void,
    private readonly intervalMs = 5000,
  ) {}

  start(): void {
    if (this.timer) return;
    const ms = Math.max(50, this.intervalMs);
    this.timer = setInterval(() => {
      try {
        this.onSample(sampleSystemMetrics(), this.step++);
      } catch {
        // Telemetry must never crash the user's loop.
      }
    }, ms);
    this.timer.unref();
  }

  stop(): void {
    if (!this.timer) return;
    clearInterval(this.timer);
    this.timer = null;
  }

  isRunning(): boolean {
    return this.timer !== null;
  }
}
