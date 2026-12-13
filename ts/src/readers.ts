import fs from 'node:fs';
import path from 'node:path';

const MCAP_MAGIC = Buffer.from([0x89, 0x4d, 0x43, 0x41, 0x50, 0x30, 0x0d, 0x0a]);
const MAX_SCAN_RECORDS = 10_000;
const MAX_META_RECORD_BYTES = 1_048_576;

export interface McapSchemaInfo {
  name: string;
  encoding: string;
  category: string;
}

export interface McapChannelInfo {
  topic: string;
  schema: string | null;
  encoding: string;
}

export interface McapInspection {
  format: 'mcap';
  magic_valid: boolean;
  size_bytes: number;
  profile: string | null;
  library: string | null;
  schemas: McapSchemaInfo[];
  channels: McapChannelInfo[];
  categories: string[];
}

export interface LeRobotCameraStream {
  name: string;
  shape: number[];
  dtype: string | null;
  video: boolean;
}

export interface LeRobotInspection {
  format: 'lerobot';
  robot_type: string | null;
  fps: number | null;
  total_episodes: number | null;
  total_frames: number | null;
  action_dim: number | null;
  state_dim: number | null;
  camera_streams: LeRobotCameraStream[];
  has_data_dir: boolean;
}

export type PathInspection =
  | McapInspection
  | LeRobotInspection
  | { format: 'file' | 'directory'; size_bytes: number };

export function classifyRoboticsSchema(schemaName: string): string {
  const leaf = schemaName.split(/[/.]/).pop() ?? schemaName;
  if (/^(Image|CompressedImage|RawImage|CameraInfo)$/i.test(leaf)) return 'vision';
  if (/^(PointCloud2|PointCloud|LaserScan)$/i.test(leaf)) return 'lidar';
  if (/^(JointState|JointTrajectory|FollowJointTrajectory)$/i.test(leaf)) return 'kinematics';
  if (/^(Twist|TwistStamped|Wrench|WrenchStamped|AckermannDrive|AckermannDriveStamped)$/i.test(leaf)) {
    return 'control';
  }
  if (/^(Imu|MagneticField)$/i.test(leaf)) return 'imu';
  if (/^(Odometry|Pose|PoseStamped|TransformStamped|TFMessage|NavSatFix)$/i.test(leaf)) {
    return 'localization';
  }
  if (/^(BatteryState|DiagnosticArray|Log)$/i.test(leaf)) return 'diagnostics';
  return 'other';
}

function readU32String(buf: Buffer, offset: number): [string, number] {
  if (offset + 4 > buf.length) return ['', buf.length];
  const len = buf.readUInt32LE(offset);
  const start = offset + 4;
  const end = Math.min(buf.length, start + len);
  return [buf.subarray(start, end).toString('utf8'), end];
}

export function inspectMcap(filePath: string): McapInspection {
  const st = fs.statSync(filePath);
  const result: McapInspection = {
    format: 'mcap',
    magic_valid: false,
    size_bytes: st.size,
    profile: null,
    library: null,
    schemas: [],
    channels: [],
    categories: [],
  };
  if (st.size < MCAP_MAGIC.length) return result;

  const fd = fs.openSync(filePath, 'r');
  try {
    const magic = Buffer.alloc(MCAP_MAGIC.length);
    fs.readSync(fd, magic, 0, MCAP_MAGIC.length, 0);
    if (!magic.equals(MCAP_MAGIC)) return result;
    result.magic_valid = true;

    const schemaById = new Map<number, string>();
    const seenSchemas = new Set<string>();
    const headerBuf = Buffer.alloc(9);
    let pos = MCAP_MAGIC.length;
    let records = 0;

    while (pos + 9 <= st.size && records < MAX_SCAN_RECORDS) {
      if (fs.readSync(fd, headerBuf, 0, 9, pos) < 9) break;
      const opcode = headerBuf[0];
      const recLen = Number(headerBuf.readBigUInt64LE(1));
      const bodyStart = pos + 9;
      if (!Number.isSafeInteger(recLen) || bodyStart + recLen > st.size) break;
      records++;

      if ((opcode === 0x01 || opcode === 0x03 || opcode === 0x04) && recLen <= MAX_META_RECORD_BYTES) {
        const body = Buffer.alloc(recLen);
        fs.readSync(fd, body, 0, recLen, bodyStart);
        if (opcode === 0x01) {
          const [profile, next] = readU32String(body, 0);
          const [library] = readU32String(body, next);
          result.profile = profile || null;
          result.library = library || null;
        } else if (opcode === 0x03 && body.length >= 2) {
          const id = body.readUInt16LE(0);
          const [name, next] = readU32String(body, 2);
          const [encoding] = readU32String(body, next);
          schemaById.set(id, name);
          if (name && !seenSchemas.has(name)) {
            seenSchemas.add(name);
            result.schemas.push({ name, encoding, category: classifyRoboticsSchema(name) });
          }
        } else if (opcode === 0x04 && body.length >= 4) {
          const schemaId = body.readUInt16LE(2);
          const [topic, next] = readU32String(body, 4);
          const [encoding] = readU32String(body, next);
          result.channels.push({
            topic,
            schema: schemaById.get(schemaId) ?? null,
            encoding,
          });
        }
      }
      // Skip raw Message (0x05), Chunk (0x06), Attachment (0x09) payloads — metadata only.
      pos = bodyStart + recLen;
    }

    result.categories = [...new Set(result.schemas.map((s) => s.category))].sort();
  } finally {
    fs.closeSync(fd);
  }
  return result;
}

function shapeDim(feature: unknown): number | null {
  if (!feature || typeof feature !== 'object') return null;
  const shape = (feature as { shape?: unknown }).shape;
  if (!Array.isArray(shape) || shape.length === 0) return null;
  const nums = shape.filter((n): n is number => typeof n === 'number' && Number.isFinite(n));
  if (nums.length === 0) return null;
  return nums.reduce((acc, n) => acc * n, 1);
}

export function inspectLeRobotDataset(dirPath: string): LeRobotInspection {
  const infoPath = path.join(dirPath, 'meta', 'info.json');
  const raw = JSON.parse(fs.readFileSync(infoPath, 'utf8')) as Record<string, unknown>;
  const features =
    raw.features && typeof raw.features === 'object' && !Array.isArray(raw.features)
      ? (raw.features as Record<string, Record<string, unknown>>)
      : {};

  const cameraStreams: LeRobotCameraStream[] = [];
  for (const [key, spec] of Object.entries(features)) {
    if (!spec || typeof spec !== 'object') continue;
    const dtype = typeof spec.dtype === 'string' ? spec.dtype : null;
    const isCam = key.startsWith('observation.images.') || dtype === 'video' || dtype === 'image';
    if (!isCam) continue;
    const shape = Array.isArray(spec.shape)
      ? spec.shape.filter((n): n is number => typeof n === 'number' && Number.isFinite(n))
      : [];
    const videoFlag =
      typeof spec.video === 'boolean' ? spec.video : dtype === 'video';
    cameraStreams.push({ name: key, shape, dtype, video: videoFlag });
  }

  const dataDir = path.join(dirPath, 'data');
  const hasDataDir = fs.existsSync(dataDir) && fs.statSync(dataDir).isDirectory();

  return {
    format: 'lerobot',
    robot_type: typeof raw.robot_type === 'string' ? raw.robot_type : null,
    fps: typeof raw.fps === 'number' ? raw.fps : null,
    total_episodes: typeof raw.total_episodes === 'number' ? raw.total_episodes : null,
    total_frames: typeof raw.total_frames === 'number' ? raw.total_frames : null,
    action_dim: shapeDim(features.action),
    state_dim: shapeDim(features['observation.state']),
    camera_streams: cameraStreams,
    has_data_dir: hasDataDir,
  };
}

export function inspectPath(targetPath: string): PathInspection {
  const st = fs.statSync(targetPath);
  if (st.isDirectory()) {
    if (fs.existsSync(path.join(targetPath, 'meta', 'info.json'))) {
      return inspectLeRobotDataset(targetPath);
    }
    return { format: 'directory', size_bytes: st.size };
  }
  if (targetPath.toLowerCase().endsWith('.mcap')) {
    return inspectMcap(targetPath);
  }
  return { format: 'file', size_bytes: st.size };
}
