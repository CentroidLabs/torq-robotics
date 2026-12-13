import { createHash, randomBytes } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  DIGEST_REGEX,
  canonicalManifestJson,
  type ManifestFileEntry,
} from './schema.js';

export interface DigestResult {
  digest: string;
  sizeBytes: number;
  manifest?: ManifestFileEntry[];
}

export interface CasPutResult extends DigestResult {
  path: string;
  deduplicated: boolean;
}

const CHUNK_SIZE = 65_536;

export function assertValidDigest(digest: string): string {
  if (!DIGEST_REGEX.test(digest)) {
    throw new Error(`Invalid content digest: ${digest}`);
  }
  return digest;
}

export function digestBuffer(data: Buffer | Uint8Array): string {
  const hex = createHash('sha256').update(data).digest('hex');
  return `sha256:${hex}`;
}

function hashFileSync(filePath: string): { hex: string; sizeBytes: number } {
  const hash = createHash('sha256');
  const buf = Buffer.allocUnsafe(CHUNK_SIZE);
  const fd = fs.openSync(filePath, 'r');
  let sizeBytes = 0;
  try {
    for (;;) {
      const n = fs.readSync(fd, buf, 0, CHUNK_SIZE, null);
      if (n === 0) break;
      hash.update(buf.subarray(0, n));
      sizeBytes += n;
    }
  } finally {
    fs.closeSync(fd);
  }
  return { hex: hash.digest('hex'), sizeBytes };
}

function isInsideRoot(root: string, candidate: string): boolean {
  const rel = path.relative(root, candidate);
  return rel === '' || (!rel.startsWith('..') && !path.isAbsolute(rel));
}

function walkDirectorySafe(rootPath: string): { entries: ManifestFileEntry[]; sizeBytes: number } {
  const realRoot = fs.realpathSync(rootPath);
  const rootStat = fs.statSync(realRoot);
  const visited = new Set<string>([`${rootStat.dev}:${rootStat.ino}`]);
  const entries: ManifestFileEntry[] = [];
  let totalBytes = 0;

  const visit = (dir: string, relPrefix: string): void => {
    const names = fs.readdirSync(dir).sort();
    for (const name of names) {
      const full = path.join(dir, name);
      const rel = relPrefix ? `${relPrefix}/${name}` : name;
      const lst = fs.lstatSync(full);

      let target = full;
      let st = lst;
      if (lst.isSymbolicLink()) {
        try {
          target = fs.realpathSync(full);
        } catch {
          throw new Error(`Dangling symlink rejected: ${rel}`);
        }
        if (!isInsideRoot(realRoot, target)) {
          throw new Error(`Symlink escapes root directory: ${rel}`);
        }
        st = fs.statSync(target);
      }

      if (st.isDirectory()) {
        const key = `${st.dev}:${st.ino}`;
        if (visited.has(key)) {
          throw new Error(`Cyclic symlink detected: ${rel}`);
        }
        visited.add(key);
        visit(target, rel);
      } else if (st.isFile()) {
        const { hex, sizeBytes } = hashFileSync(target);
        entries.push([rel, sizeBytes, hex]);
        totalBytes += sizeBytes;
      }
    }
  };

  visit(realRoot, '');
  return { entries, sizeBytes: totalBytes };
}

export function digestPath(targetPath: string): DigestResult {
  const lst = fs.lstatSync(targetPath);
  const st = lst.isSymbolicLink() ? fs.statSync(targetPath) : lst;

  if (st.isFile()) {
    const { hex, sizeBytes } = hashFileSync(targetPath);
    const entries: ManifestFileEntry[] = [[path.basename(targetPath), sizeBytes, hex]];
    const canonical = canonicalManifestJson(entries);
    const digest = digestBuffer(Buffer.from(canonical, 'utf8'));
    return { digest, sizeBytes, manifest: entries };
  }
  if (st.isDirectory()) {
    const { entries, sizeBytes } = walkDirectorySafe(targetPath);
    const canonical = canonicalManifestJson(entries);
    const digest = digestBuffer(Buffer.from(canonical, 'utf8'));
    return { digest, sizeBytes, manifest: entries };
  }
  throw new Error(`Unsupported file type at ${targetPath}`);
}

export class LocalCas {
  readonly root: string;

  constructor(rootDir: string) {
    this.root = path.resolve(rootDir);
  }

  pathFor(digest: string): string {
    assertValidDigest(digest);
    const hex = digest.slice('sha256:'.length);
    const resolved = path.resolve(this.root, 'sha256', hex.slice(0, 2), hex);
    if (!isInsideRoot(this.root, resolved) || resolved === this.root) {
      throw new Error(`CAS path escapes root: ${digest}`);
    }
    return resolved;
  }

  has(digest: string): boolean {
    return fs.existsSync(this.pathFor(digest));
  }

  get(digest: string): string | null {
    const target = this.pathFor(digest);
    return fs.existsSync(target) ? target : null;
  }

  putBuffer(data: Buffer | Uint8Array): CasPutResult {
    const digest = digestBuffer(data);
    const dest = this.pathFor(digest);
    if (fs.existsSync(dest)) {
      return { digest, sizeBytes: data.byteLength, path: dest, deduplicated: true };
    }
    const tmpDir = path.join(this.root, '.tmp');
    fs.mkdirSync(tmpDir, { recursive: true });
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    const tmp = path.join(tmpDir, `${digest.slice(7, 19)}-${process.pid}-${randomBytes(4).toString('hex')}`);
    try {
      fs.writeFileSync(tmp, data);
      fs.renameSync(tmp, dest);
      return { digest, sizeBytes: data.byteLength, path: dest, deduplicated: false };
    } catch (err) {
      fs.rmSync(tmp, { force: true });
      if (fs.existsSync(dest)) {
        return { digest, sizeBytes: data.byteLength, path: dest, deduplicated: true };
      }
      throw err;
    }
  }

  put(sourcePath: string): CasPutResult {
    const info = digestPath(sourcePath);
    const dest = this.pathFor(info.digest);
    if (fs.existsSync(dest)) {
      return { ...info, path: dest, deduplicated: true };
    }
    const tmpDir = path.join(this.root, '.tmp');
    fs.mkdirSync(tmpDir, { recursive: true });
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    const staging = path.join(
      tmpDir,
      `${info.digest.slice(7, 19)}-${process.pid}-${randomBytes(4).toString('hex')}`,
    );
    try {
      const srcStat = fs.statSync(sourcePath);
      if (srcStat.isDirectory() && info.manifest) {
        const realSrc = fs.realpathSync(sourcePath);
        fs.mkdirSync(staging, { recursive: true });
        for (const [rel] of info.manifest) {
          const srcFile = path.resolve(realSrc, rel);
          const dstFile = path.resolve(staging, rel);
          if (!isInsideRoot(realSrc, srcFile) || !isInsideRoot(staging, dstFile)) {
            throw new Error(`Unsafe manifest path: ${rel}`);
          }
          fs.mkdirSync(path.dirname(dstFile), { recursive: true });
          fs.copyFileSync(srcFile, dstFile);
        }
      } else {
        fs.copyFileSync(sourcePath, staging);
      }
      fs.renameSync(staging, dest);
      return { ...info, path: dest, deduplicated: false };
    } catch (err) {
      fs.rmSync(staging, { recursive: true, force: true });
      if (fs.existsSync(dest)) {
        return { ...info, path: dest, deduplicated: true };
      }
      throw err;
    }
  }
}
