#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { digestPath } from './cas.js';
import { inspectPath } from './readers.js';
import { syncLocalRuns, type LocalRunRecord } from './sinks.js';

interface ParsedArgs {
  command: string | null;
  positionals: string[];
  flags: Record<string, string | boolean>;
}

function parseArgv(argv: string[]): ParsedArgs {
  const positionals: string[] = [];
  const flags: Record<string, string | boolean> = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') {
      flags.help = true;
    } else if (arg === '--json') {
      flags.json = true;
    } else if (arg.startsWith('--')) {
      const eq = arg.indexOf('=');
      if (eq !== -1) {
        flags[arg.slice(2, eq)] = arg.slice(eq + 1);
      } else {
        const key = arg.slice(2);
        const next = argv[i + 1];
        if (next !== undefined && !next.startsWith('--')) {
          flags[key] = next;
          i++;
        } else {
          flags[key] = true;
        }
      }
    } else {
      positionals.push(arg);
    }
  }
  const [command = null, ...rest] = positionals;
  return { command, positionals: rest, flags };
}

function usage(): string {
  return [
    'torq — Open Robotics & AI Experiment Logging CLI',
    '',
    'Commands:',
    '  torq runs [--dir <path>] [--json]                              List local runs',
    '  torq sync [--dir <path>] [--url <url>] [--api-key <key>] [--json]  Sync local runs to Torq',
    '  torq inspect <path> [--json]                                   Inspect MCAP/LeRobot/file + SHA-256',
  ].join('\n');
}

function listLocalRuns(baseDir: string): Array<LocalRunRecord & { synced: boolean }> {
  const runsDir = path.join(path.resolve(baseDir), 'runs');
  if (!fs.existsSync(runsDir)) return [];
  const runs: Array<LocalRunRecord & { synced: boolean }> = [];
  for (const entry of fs.readdirSync(runsDir)) {
    const dir = path.join(runsDir, entry);
    const runFile = path.join(dir, 'run.json');
    if (!fs.existsSync(runFile)) continue;
    try {
      const rec = JSON.parse(fs.readFileSync(runFile, 'utf8')) as LocalRunRecord;
      runs.push({ ...rec, synced: fs.existsSync(path.join(dir, '.synced.json')) });
    } catch {
      // Skip malformed run metadata
    }
  }
  return runs.sort((a, b) => (a.created_at < b.created_at ? 1 : -1));
}

export interface CliIo {
  stdout: (line: string) => void;
  stderr: (line: string) => void;
}

export async function runCli(
  argv: string[],
  io: CliIo = { stdout: (s) => console.log(s), stderr: (s) => console.error(s) },
): Promise<number> {
  const { command, positionals, flags } = parseArgv(argv);
  const asJson = Boolean(flags.json);

  if (!command || flags.help) {
    io.stdout(usage());
    return 0;
  }

  if (command === 'runs') {
    const dir = typeof flags.dir === 'string' ? flags.dir : (process.env.TORQ_LOCAL_DIR ?? '.torq');
    const runs = listLocalRuns(dir);
    if (asJson) {
      io.stdout(JSON.stringify(runs, null, 2));
      return 0;
    }
    if (runs.length === 0) {
      io.stdout(`No local runs found in ${path.resolve(dir)}`);
      return 0;
    }
    for (const r of runs) {
      const synced = r.synced ? 'synced' : 'local';
      io.stdout(`${r.id}  ${r.status.padEnd(10)}  ${synced.padEnd(6)}  ${r.project}/${r.name}`);
    }
    return 0;
  }

  if (command === 'sync') {
    const dir = typeof flags.dir === 'string' ? flags.dir : (process.env.TORQ_LOCAL_DIR ?? '.torq');
    const serverUrl =
      typeof flags.url === 'string' ? flags.url : (process.env.TORQ_URL ?? 'http://localhost:8000');
    const apiKey =
      typeof flags['api-key'] === 'string' ? flags['api-key'] : process.env.TORQ_API_KEY;
    const report = await syncLocalRuns(dir, { serverUrl, apiKey });
    if (asJson) {
      io.stdout(JSON.stringify(report, null, 2));
    } else {
      io.stdout(
        `Synced: ${report.synced.length}, Skipped: ${report.skipped.length}, Failed: ${report.failed.length}`,
      );
      for (const f of report.failed) {
        io.stderr(`  failed ${f.localRunId}: ${f.error}`);
      }
    }
    return report.failed.length > 0 ? 1 : 0;
  }

  if (command === 'inspect') {
    const target = positionals[0];
    if (!target) {
      io.stderr('Usage: torq inspect <path> [--json]');
      return 1;
    }
    const resolved = path.resolve(target);
    const inspection = inspectPath(resolved);
    const digestInfo = digestPath(resolved);
    const payload = {
      path: resolved,
      digest: digestInfo.digest,
      size_bytes: digestInfo.sizeBytes,
      file_count: digestInfo.manifest ? digestInfo.manifest.length : 1,
      inspection,
    };
    if (asJson) {
      io.stdout(JSON.stringify(payload, null, 2));
    } else {
      io.stdout(`Path:   ${payload.path}`);
      io.stdout(`Format: ${inspection.format}`);
      io.stdout(`Digest: ${payload.digest}`);
      io.stdout(`Size:   ${payload.size_bytes} bytes (${payload.file_count} file(s))`);
    }
    return 0;
  }

  io.stderr(`Unknown command: ${command}\n\n${usage()}`);
  return 1;
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(fs.realpathSync(process.argv[1])).href
) {
  runCli(process.argv.slice(2))
    .then((code) => {
      process.exitCode = code;
    })
    .catch((err) => {
      console.error(err instanceof Error ? err.message : String(err));
      process.exitCode = 1;
    });
}
