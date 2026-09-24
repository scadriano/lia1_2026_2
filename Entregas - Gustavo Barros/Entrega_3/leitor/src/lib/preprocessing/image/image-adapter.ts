import { createTensor, describeTensor } from "@/lib/onnx/tensor-utils";
import type { ModelManifest } from "@/lib/manifest/types";
import { PipelineError, type ModelContext, type PreprocessingAdapter } from "../types";

type ImageConfig = {
  type: string; width?: number; height?: number; channels?: number;
  layout?: "NCHW"|"NHWC"; color_order?: "RGB"|"BGR";
  scale?: number; mean?: number[]; std?: number[];
  resize?: "stretch";
};

function numberField(config: Record<string, unknown>, key: string, fallback: number) {
  return typeof config[key] === "number" ? config[key] as number : fallback;
}

export const imagePreprocessingAdapter: PreprocessingAdapter = {
  id: "image",
  inputKind: "image",
  supports(manifest: ModelManifest) { return manifest.preprocessing?.type === "image"; },
  async preprocess(input: unknown, context: ModelContext) {
    if (!(input instanceof File) || !input.type.startsWith("image/")) {
      throw new PipelineError("Choose an image file before running inference.");
    }
    const manifest = context.manifest;
    if (!manifest?.preprocessing) throw new PipelineError("Image preprocessing configuration is missing.");
    const config = manifest.preprocessing as ImageConfig & Record<string, unknown>;
    const spec = manifest.inputs[0];
    const sessionInput = context.inputs.find(m => m.name === spec?.name) ?? context.inputs[0];
    if (!sessionInput) throw new PipelineError("The model does not expose an input tensor.");

    const declared = spec?.shape ?? sessionInput.shape;
    const layout = config.layout ?? "NCHW";
    const inferredH = layout === "NCHW" ? declared[2] : declared[1];
    const inferredW = layout === "NCHW" ? declared[3] : declared[2];
    const width = numberField(config, "width", typeof inferredW === "number" ? inferredW : 224);
    const height = numberField(config, "height", typeof inferredH === "number" ? inferredH : 224);
    const channels = numberField(config, "channels", 3);
    if (channels !== 3) throw new PipelineError(`Image adapter currently supports 3-channel RGB/BGR models; manifest requests ${channels}.`);

    const bitmap = await createImageBitmap(input);
    const sourceWidth = bitmap.width; const sourceHeight = bitmap.height;
    const canvas = document.createElement("canvas"); canvas.width = width; canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) throw new PipelineError("The browser could not create an image preprocessing canvas.");
    ctx.drawImage(bitmap, 0, 0, width, height); bitmap.close();
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const scale = typeof config.scale === "number" ? config.scale : 1 / 255;
    const mean = Array.isArray(config.mean) ? config.mean : [0,0,0];
    const std = Array.isArray(config.std) ? config.std : [1,1,1];
    const bgr = config.color_order === "BGR";
    const values = new Array<number>(width * height * 3);
    for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
      const p=(y*width+x)*4; const rgb=[rgba[p],rgba[p+1],rgba[p+2]]; const ordered=bgr?[rgb[2],rgb[1],rgb[0]]:rgb;
      for(let c=0;c<3;c++){
        const v=(ordered[c]*scale-(mean[c]??0))/(std[c]??1);
        const i=layout==="NCHW" ? c*height*width+y*width+x : (y*width+x)*3+c;
        values[i]=v;
      }
    }
    const dims = layout === "NCHW" ? [1,3,height,width] : [1,height,width,3];
    const dtype = spec?.dtype ?? sessionInput.dtype ?? "float32";
    const tensor = createTensor(context.ort, dtype, values, dims);
    return { feeds:{[spec?.name ?? sessionInput.name]:tensor}, steps:[
      {label:"Original image",value:`${input.name} · ${sourceWidth}×${sourceHeight} → ${width}×${height}`},
      {label:"Resize",value:`${width} × ${height} (stretch)`},
      {label:"Color / layout",value:`${config.color_order ?? "RGB"} · ${layout}`},
      {label:"Normalization",value:`scale=${scale}; mean=[${mean.join(", ")}]; std=[${std.join(", ")}]`},
      {label:"Tensor",value:describeTensor(tensor)},
    ]};
  }
};
