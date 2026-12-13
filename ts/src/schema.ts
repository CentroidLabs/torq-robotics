export const ID_PREFIXES = ['wsp', 'prj', 'art', 'run', 'stu', 'dsh', 'key'] as const;
export type IdPrefix = (typeof ID_PREFIXES)[number];

const CROCKFORD = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
export const ID_REGEX = /^(wsp|prj|art|run|stu|dsh|key)_[0-9A-HJKMNP-TV-Z]{26}$/;
export const DIGEST_REGEX = /^sha256:[0-9a-f]{64}$/;

export type Sensitivity = 'public' | 'internal' | 'restricted';

export type FailureKind =
  | 'oom'
  | 'timeout'
  | 'preempted'
  | 'precondition'
  | 'bad_input'
  | 'policy_denied'
  | 'budget_denied'
  | 'recipe_error'
  | 'infra_error'
  | 'cancelled'
  | 'unknown';

export interface CodeRef {
  repo: string | null;
  commit: string | null;
  dirty: boolean;
  diff_digest: string | null;
}

export interface EnvironmentRef {
  image_digest: string | null;
  python: string | null;
  packages_digest: string | null;
  plugins: Record<string, string>;
}

export interface MetricPoint {
  key: string;
  step: number;
  value: number;
  t?: string;
}

export interface RunEventCreate {
  level: 'debug' | 'info' | 'warn' | 'error';
  message: string;
  data: Record<string, unknown>;
  t?: string;
}

let lastMs = 0;
const lastRand = new Uint8Array(10);

function randomBytes10(): Uint8Array {
  const bytes = new Uint8Array(10);
  if (typeof globalThis.crypto !== 'undefined' && globalThis.crypto.getRandomValues) {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 10; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  return bytes;
}

/** Generate a monotonically ordered prefixed ULID (browser & Node safe). */
export function newId(prefix: IdPrefix): string {
  const now = Date.now();
  let t = now;
  const timeChars = new Array<string>(10);
  for (let i = 9; i >= 0; i--) {
    timeChars[i] = CROCKFORD[t % 32];
    t = Math.floor(t / 32);
  }

  if (now === lastMs) {
    // Monotonic increment in 80-bit random portion
    for (let i = 9; i >= 0; i--) {
      if (lastRand[i] < 255) {
        lastRand[i]++;
        break;
      }
      lastRand[i] = 0;
    }
  } else {
    lastMs = now;
    lastRand.set(randomBytes10());
  }

  // Encode 80 bits (10 bytes) into 16 Crockford base32 characters
  let bits = 0n;
  for (let i = 0; i < 10; i++) {
    bits = (bits << 8n) | BigInt(lastRand[i]);
  }
  const randChars = new Array<string>(16);
  for (let i = 15; i >= 0; i--) {
    randChars[i] = CROCKFORD[Number(bits & 31n)];
    bits >>= 5n;
  }

  return `${prefix}_${timeChars.join('')}${randChars.join('')}`;
}

export function isValidId(value: string, expectedPrefix?: IdPrefix): boolean {
  if (!ID_REGEX.test(value)) return false;
  if (expectedPrefix && !value.startsWith(`${expectedPrefix}_`)) return false;
  return true;
}

export function isValidDigest(value: string): boolean {
  return DIGEST_REGEX.test(value);
}

/**
 * Deterministic canonical JSON matching Python's
 * `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
 */
export function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map(canonicalJson).join(',')}]`;
  }
  const keys = Object.keys(value as Record<string, unknown>).sort();
  const pairs: string[] = [];
  for (const k of keys) {
    const v = (value as Record<string, unknown>)[k];
    if (v !== undefined) {
      pairs.push(`${JSON.stringify(k)}:${canonicalJson(v)}`);
    }
  }
  return `{${pairs.join(',')}}`;
}

export type ManifestFileEntry = readonly [relpath: string, sizeBytes: number, sha256Hex: string];

/** Build the canonical JSON string hashed to produce an artifact manifest digest. */
export function canonicalManifestJson(files: readonly ManifestFileEntry[]): string {
  const sorted = [...files].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  return canonicalJson({ files: sorted });
}
