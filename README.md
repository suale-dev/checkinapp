# Face Pass — local mobile face-recognition POC

A deliberately small browser-only POC for evaluating one-session face recognition with roughly 20–50 people. Camera frames and embeddings never leave the browser. Enrollments are held only in JavaScript memory and disappear on reload.

The camera starts with the rear lens. Use the switch-camera button in the preview to move between rear and front cameras without resetting the current enrollment/check-in session.

**Live app:** <https://suale-dev.github.io/checkinapp/>

## Run it

```bash
npm install
npm run dev -- --host 0.0.0.0
```

Opening `http://localhost:5173` works on the development computer. A phone requires a **secure HTTPS origin** for `getUserMedia`; plain `http://<LAN-IP>:5173` will not get camera permission.

The quickest phone test is to expose the local Vite port through an HTTPS development tunnel, for example:

```bash
cloudflared tunnel --url http://localhost:5173
```

Open the printed `https://…trycloudflare.com` URL in Safari/Chrome on the phone. The tunnel delivers static app/model files; face images and embeddings still stay inside the phone browser and are never sent by this app. For a fully LAN-only setup, create a locally trusted certificate (for example with `mkcert`) and put an HTTPS reverse proxy in front of port 5173.

## Recognition pipeline

| Part | Choice |
| --- | --- |
| Face location/alignment | MediaPipe Face Landmarker, float16 task bundle |
| Embedding model | OpenCV Zoo SFace (MobileFaceNet trained with SFace loss), INT8 ONNX |
| Runtime | ONNX Runtime Web 1.27, single-threaded WASM for consistent iOS/Android support |
| Embedding | 128 float values, L2-normalized after inference |
| Alignment | Five landmarks (eye centers, nose tip, mouth corners) similarity-warped to SFace's 112×112 reference template |
| Model input | RGB, planar NCHW `[1, 3, 112, 112]`, float32 values in `[0, 255]` |
| Match | Cosine similarity; mean of the best two enrollment samples per person |

Enrollment collects up to six acceptable embeddings over about 2 seconds and requires at least three. The same `FaceEngine.embed()` method is used for enrollment and check-in, so alignment, color order, tensor layout, model, and normalization cannot drift between the two paths.

The UI starts at a conservative **0.42** threshold for a small roster. OpenCV's published SFace reference threshold is 0.363 on LFW. Use the settings sheet to tune it against your actual phone, lighting, poses, hats, and population. Raise it to reduce false accepts; lower it to reduce false rejects. Treat this POC as an accuracy experiment, not an authentication or safety system.

Successful matches are suppressed for 10 seconds by default, so consecutive frames do not create duplicate check-ins. The threshold and cooldown are configurable in the UI.

## Licenses and assets

- SFace model and OpenCV Zoo files: Apache License 2.0. Model source: `opencv/opencv_zoo`, `models/face_recognition_sface`.
- MediaPipe source/package: Apache License 2.0. The Face Landmarker model is the public float16 task bundle referenced by Google's MediaPipe documentation.
- ONNX Runtime: MIT License.

All model and WASM files are served from `public/` at runtime. There are no runtime CDN, analytics, telemetry, or API requests in the application code.

## Evaluation notes

Enroll each person once in representative indoor light. For a useful comparison set, record attempts in brighter/dimmer light, about 20–30° left/right, and with/without a hat. Keep the face at least ~120 source pixels wide. With only one enrollment session, large pose or lighting changes are expected to be harder; collecting more varied embeddings per person would be the first production-oriented improvement.

This app intentionally has no persistence, backend, liveness detection, anti-spoofing, or biometric consent workflow.
