/**
 * Minimal, best-effort reader for top-level ONNX ModelProto fields.
 * Only reads what is genuinely present in the file; never invents values.
 */
export interface OnnxFileInfo {
  irVersion?: number;
  producerName?: string;
  producerVersion?: string;
  domain?: string;
  opsetImports: { domain: string; version: number }[];
}

class Reader {
  private offset = 0;
  constructor(private readonly view: Uint8Array) {}

  get done(): boolean {
    return this.offset >= this.view.length;
  }

  varint(): number {
    let result = 0;
    let shift = 0;
    while (this.offset < this.view.length) {
      const byte = this.view[this.offset++];
      result += (byte & 0x7f) * Math.pow(2, shift);
      if ((byte & 0x80) === 0) break;
      shift += 7;
      if (shift > 56) break;
    }
    return result;
  }

  bytes(): Uint8Array {
    const length = this.varint();
    const slice = this.view.subarray(this.offset, this.offset + length);
    this.offset += length;
    return slice;
  }

  skip(wireType: number): void {
    if (wireType === 0) this.varint();
    else if (wireType === 1) this.offset += 8;
    else if (wireType === 2) this.bytes();
    else if (wireType === 5) this.offset += 4;
    else this.offset = this.view.length;
  }
}

const decoder = new TextDecoder();

export function readOnnxFileInfo(buffer: ArrayBuffer): OnnxFileInfo {
  const info: OnnxFileInfo = { opsetImports: [] };
  try {
    const reader = new Reader(new Uint8Array(buffer));
    while (!reader.done) {
      const key = reader.varint();
      const field = key >>> 3;
      const wireType = key & 0x07;
      if (field === 1 && wireType === 0) info.irVersion = reader.varint();
      else if (field === 2 && wireType === 2) info.producerName = decoder.decode(reader.bytes());
      else if (field === 3 && wireType === 2) info.producerVersion = decoder.decode(reader.bytes());
      else if (field === 4 && wireType === 2) info.domain = decoder.decode(reader.bytes());
      else if (field === 8 && wireType === 2) {
        const sub = new Reader(reader.bytes());
        let domain = "";
        let version = 0;
        while (!sub.done) {
          const subKey = sub.varint();
          const subField = subKey >>> 3;
          const subWire = subKey & 0x07;
          if (subField === 1 && subWire === 2) domain = decoder.decode(sub.bytes());
          else if (subField === 2 && subWire === 0) version = sub.varint();
          else sub.skip(subWire);
        }
        info.opsetImports.push({ domain: domain || "ai.onnx", version });
      } else reader.skip(wireType);
    }
  } catch {
    /* best-effort: return whatever was parsed */
  }
  return info;
}
