import {
  FaceLandmarker,
  FilesetResolver,
  type FaceLandmarkerOptions,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web/wasm';

export type FaceObservation = {
  landmarks: NormalizedLandmark[];
  box: { x: number; y: number; width: number; height: number };
};

const INPUT_SIZE = 112;
const ASSET_BASE = import.meta.env.BASE_URL;
const TEMPLATE = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
] as const;

const meanPoint = (points: Array<[number, number]>): [number, number] => [
  points.reduce((sum, point) => sum + point[0], 0) / points.length,
  points.reduce((sum, point) => sum + point[1], 0) / points.length,
];

const averageLandmarks = (
  landmarks: NormalizedLandmark[],
  indices: number[],
  width: number,
  height: number,
): [number, number] => [
  indices.reduce((sum, index) => sum + landmarks[index].x * width, 0) / indices.length,
  indices.reduce((sum, index) => sum + landmarks[index].y * height, 0) / indices.length,
];

function similarityTransform(source: Array<[number, number]>) {
  const sourceMean = meanPoint(source);
  const targetMean = meanPoint(TEMPLATE.map((point) => [...point] as [number, number]));
  let denominator = 0;
  let real = 0;
  let imaginary = 0;

  source.forEach(([x, y], index) => {
    const sx = x - sourceMean[0];
    const sy = y - sourceMean[1];
    const tx = TEMPLATE[index][0] - targetMean[0];
    const ty = TEMPLATE[index][1] - targetMean[1];
    denominator += sx * sx + sy * sy;
    real += sx * tx + sy * ty;
    imaginary += sx * ty - sy * tx;
  });

  const a = real / denominator;
  const b = imaginary / denominator;
  return {
    a,
    b,
    c: -b,
    d: a,
    e: targetMean[0] - a * sourceMean[0] + b * sourceMean[1],
    f: targetMean[1] - b * sourceMean[0] - a * sourceMean[1],
  };
}

function l2Normalize(values: Float32Array): Float32Array {
  const length = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
  return Float32Array.from(values, (value) => value / Math.max(length, 1e-12));
}

export class FaceEngine {
  private landmarker?: FaceLandmarker;
  private recognizer?: ort.InferenceSession;
  private readonly alignedCanvas = document.createElement('canvas');
  private readonly alignedContext: CanvasRenderingContext2D;
  private readonly frameCanvas = document.createElement('canvas');
  private readonly frameContext: CanvasRenderingContext2D;

  constructor() {
    this.alignedCanvas.width = INPUT_SIZE;
    this.alignedCanvas.height = INPUT_SIZE;
    const context = this.alignedCanvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas is not supported in this browser.');
    this.alignedContext = context;
    const frameContext = this.frameCanvas.getContext('2d');
    if (!frameContext) throw new Error('Canvas is not supported in this browser.');
    this.frameContext = frameContext;
  }

  async initialize(): Promise<void> {
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.wasmPaths = `${ASSET_BASE}ort/`;

    const [vision, recognizer] = await Promise.all([
      FilesetResolver.forVisionTasks(`${ASSET_BASE}wasm`),
      ort.InferenceSession.create(`${ASSET_BASE}models/sface-int8.onnx`, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      }),
    ]);

    const landmarkerOptions: FaceLandmarkerOptions = {
      baseOptions: {
        modelAssetPath: `${ASSET_BASE}models/face-landmarker.task`,
        delegate: 'GPU' as const,
      },
      runningMode: 'VIDEO',
      numFaces: 5,
      minFaceDetectionConfidence: 0.6,
      minFacePresenceConfidence: 0.6,
      minTrackingConfidence: 0.6,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    };
    try {
      this.landmarker = await FaceLandmarker.createFromOptions(vision, landmarkerOptions);
    } catch {
      this.landmarker = await FaceLandmarker.createFromOptions(vision, {
        ...landmarkerOptions,
        baseOptions: { ...landmarkerOptions.baseOptions, delegate: 'CPU' },
      });
    }
    this.recognizer = recognizer;
  }

  detect(video: HTMLVideoElement, timestamp: number): FaceObservation[] {
    if (!this.landmarker) return [];
    const result = this.landmarker.detectForVideo(video, timestamp);
    if (this.frameCanvas.width !== video.videoWidth || this.frameCanvas.height !== video.videoHeight) {
      this.frameCanvas.width = video.videoWidth;
      this.frameCanvas.height = video.videoHeight;
    }
    this.frameContext.drawImage(video, 0, 0, video.videoWidth, video.videoHeight);
    return result.faceLandmarks.map((landmarks) => {
      const xs = landmarks.map((point) => point.x);
      const ys = landmarks.map((point) => point.y);
      const minX = Math.max(0, Math.min(...xs));
      const minY = Math.max(0, Math.min(...ys));
      const maxX = Math.min(1, Math.max(...xs));
      const maxY = Math.min(1, Math.max(...ys));
      return {
        landmarks,
        box: { x: minX, y: minY, width: maxX - minX, height: maxY - minY },
      };
    });
  }

  isGoodEnrollmentFace(face: FaceObservation, video: HTMLVideoElement): boolean {
    const pixelsWide = face.box.width * video.videoWidth;
    const rightEye = averageLandmarks(face.landmarks, [33, 133], video.videoWidth, video.videoHeight);
    const leftEye = averageLandmarks(face.landmarks, [362, 263], video.videoWidth, video.videoHeight);
    const eyeAngle = Math.abs(Math.atan2(leftEye[1] - rightEye[1], leftEye[0] - rightEye[0]) * 180 / Math.PI);
    return pixelsWide >= 120 && eyeAngle <= 18;
  }

  async embed(video: HTMLVideoElement, face: FaceObservation): Promise<Float32Array> {
    if (!this.recognizer) throw new Error('Recognition model is not ready.');
    const { videoWidth: width, videoHeight: height } = video;
    const source: Array<[number, number]> = [
      averageLandmarks(face.landmarks, [33, 133], width, height),
      averageLandmarks(face.landmarks, [362, 263], width, height),
      averageLandmarks(face.landmarks, [1], width, height),
      averageLandmarks(face.landmarks, [61], width, height),
      averageLandmarks(face.landmarks, [291], width, height),
    ];
    const transform = similarityTransform(source);
    const context = this.alignedContext;
    context.clearRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    context.save();
    context.setTransform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
    context.drawImage(this.frameCanvas, 0, 0, width, height);
    context.restore();

    const rgba = context.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const channels = INPUT_SIZE * INPUT_SIZE;
    const input = new Float32Array(channels * 3);
    for (let pixel = 0; pixel < channels; pixel += 1) {
      input[pixel] = rgba[pixel * 4];
      input[channels + pixel] = rgba[pixel * 4 + 1];
      input[channels * 2 + pixel] = rgba[pixel * 4 + 2];
    }

    const inputName = this.recognizer.inputNames[0];
    const result = await this.recognizer.run({
      [inputName]: new ort.Tensor('float32', input, [1, 3, INPUT_SIZE, INPUT_SIZE]),
    });
    return l2Normalize(result[this.recognizer.outputNames[0]].data as Float32Array);
  }
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  let score = 0;
  for (let index = 0; index < a.length; index += 1) score += a[index] * b[index];
  return score;
}
