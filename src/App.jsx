import { useEffect, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import * as faceLandmarksDetection from "@tensorflow-models/face-landmarks-detection";
import * as handPoseDetection from "@tensorflow-models/hand-pose-detection";

const ASCII_PALETTE = "@%#*+=-:.,";
const TARGET_COLUMNS = 200;

const clamp = (value, minimum, maximum) => Math.min(maximum, Math.max(minimum, value));

const createBoxPolygon = (left, top, right, bottom) => [
  { x: left, y: top },
  { x: right, y: top },
  { x: right, y: bottom },
  { x: left, y: bottom },
];

const getPointsBounds = (points) => {
  if (!points.length) {
    return null;
  }

  return points.reduce(
    (bounds, point) => ({
      minX: Math.min(bounds.minX, point.x),
      minY: Math.min(bounds.minY, point.y),
      maxX: Math.max(bounds.maxX, point.x),
      maxY: Math.max(bounds.maxY, point.y),
    }),
    {
      minX: Number.POSITIVE_INFINITY,
      minY: Number.POSITIVE_INFINITY,
      maxX: Number.NEGATIVE_INFINITY,
      maxY: Number.NEGATIVE_INFINITY,
    },
  );
};

const createExpandedRegion = (points, width, height, paddingRatio) => {
  const bounds = getPointsBounds(points);

  if (!bounds) {
    return null;
  }

  const regionWidth = bounds.maxX - bounds.minX;
  const regionHeight = bounds.maxY - bounds.minY;
  const paddingX = Math.max(24, regionWidth * paddingRatio);
  const paddingY = Math.max(24, regionHeight * paddingRatio);

  return createBoxPolygon(
    clamp(bounds.minX - paddingX, 0, width - 1),
    clamp(bounds.minY - paddingY, 0, height - 1),
    clamp(bounds.maxX + paddingX, 0, width - 1),
    clamp(bounds.maxY + paddingY, 0, height - 1),
  );
};

const createRegionFromDetection = (detection, width, height, paddingRatio) => {
  if (detection?.box) {
    const { box } = detection;
    const paddingX = Math.max(36, box.width * paddingRatio);
    const paddingY = Math.max(36, box.height * paddingRatio);

    return createBoxPolygon(
      clamp(box.xMin - paddingX, 0, width - 1),
      clamp(box.yMin - paddingY, 0, height - 1),
      clamp(box.xMax + paddingX, 0, width - 1),
      clamp(box.yMax + paddingY, 0, height - 1),
    );
  }

  if (detection?.keypoints) {
    const points = detection.keypoints.filter(
      (keypoint) => Number.isFinite(keypoint.x) && Number.isFinite(keypoint.y),
    );

    return createExpandedRegion(points, width, height, paddingRatio);
  }

  return null;
};

const buildConvexHull = (points) => {
  if (points.length <= 3) {
    return points;
  }

  const sortedPoints = [...points].sort((left, right) => {
    if (left.x === right.x) {
      return left.y - right.y;
    }

    return left.x - right.x;
  });

  const cross = (origin, left, right) =>
    (left.x - origin.x) * (right.y - origin.y) - (left.y - origin.y) * (right.x - origin.x);

  const lowerHull = [];
  for (const point of sortedPoints) {
    while (lowerHull.length >= 2 && cross(lowerHull[lowerHull.length - 2], lowerHull[lowerHull.length - 1], point) <= 0) {
      lowerHull.pop();
    }
    lowerHull.push(point);
  }

  const upperHull = [];
  for (let index = sortedPoints.length - 1; index >= 0; index -= 1) {
    const point = sortedPoints[index];
    while (upperHull.length >= 2 && cross(upperHull[upperHull.length - 2], upperHull[upperHull.length - 1], point) <= 0) {
      upperHull.pop();
    }
    upperHull.push(point);
  }

  lowerHull.pop();
  upperHull.pop();

  return lowerHull.concat(upperHull);
};

const isPointInPolygon = (x, y, polygon) => {
  if (polygon.length < 3) {
    return false;
  }

  let inside = false;

  for (let currentIndex = 0, previousIndex = polygon.length - 1; currentIndex < polygon.length; previousIndex = currentIndex, currentIndex += 1) {
    const currentPoint = polygon[currentIndex];
    const previousPoint = polygon[previousIndex];
    const intersects =
      currentPoint.y > y !== previousPoint.y > y &&
      x < ((previousPoint.x - currentPoint.x) * (y - currentPoint.y)) / (previousPoint.y - currentPoint.y) + currentPoint.x;

    if (intersects) {
      inside = !inside;
    }
  }

  return inside;
};

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const frameRef = useRef(0);
  const lastFrameTimeRef = useRef(0);
  const detectionFrameRef = useRef(0);
  const cachedFacePolygonsRef = useRef([]);
  const cachedHandPolygonsRef = useRef([]);
  const isProcessingRef = useRef(false);
  const cameraActiveRef = useRef(false);
  const cameraSessionRef = useRef(0);
  const isCameraStartingRef = useRef(false);
  const faceDetectorRef = useRef(null);
  const handDetectorRef = useRef(null);
  const lastAsciiRef = useRef("");
  const [cameraState, setCameraState] = useState("idle");
  const [cameraError, setCameraError] = useState("");
  const [asciiArt, setAsciiArt] = useState("Loading AI model...");

  const releaseCamera = () => {
    cameraActiveRef.current = false;
    cameraSessionRef.current += 1;
    lastFrameTimeRef.current = 0;
    detectionFrameRef.current = 0;
    cachedFacePolygonsRef.current = [];
    cachedHandPolygonsRef.current = [];

    if (frameRef.current) {
      cancelAnimationFrame(frameRef.current);
      frameRef.current = 0;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
  };

  const stopCamera = () => {
    releaseCamera();
    setCameraState("idle");
    setCameraError("");
    setAsciiArt("Camera stopped. Start Again.");
    lastAsciiRef.current = "";
  };

  const capturePicture = async () => {
    if (cameraState !== "live" || !asciiArt.trim()) {
      setCameraError("Start the camera and wait for ASCII art before capturing.");
      return;
    }

    const asciiView = document.querySelector(".ascii-view");
    const computedStyle = asciiView ? window.getComputedStyle(asciiView) : null;
    const rootStyle = window.getComputedStyle(document.documentElement);
    const fontSize = computedStyle ? Number.parseFloat(computedStyle.fontSize) : 16;
    const lineHeight = computedStyle ? Number.parseFloat(computedStyle.lineHeight) : fontSize;
    const fontFamily = computedStyle?.fontFamily || "'Courier New', Courier, monospace";
    const textColor = computedStyle?.color || "#009B77";
    const backgroundColor = computedStyle?.backgroundColor || "#000000";
    const footerColor = "#ffffff";
    const footerFontFamily = rootStyle.fontFamily || "Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";

    const captureCanvas = document.createElement("canvas");
    const pixelRatio = window.devicePixelRatio || 1;
    captureCanvas.width = Math.floor(window.innerWidth * pixelRatio);
    captureCanvas.height = Math.floor(window.innerHeight * pixelRatio);
    captureCanvas.style.width = `${window.innerWidth}px`;
    captureCanvas.style.height = `${window.innerHeight}px`;

    const context = captureCanvas.getContext("2d");

    if (!context) {
      setCameraError("Unable to create a capture canvas.");
      return;
    }

    context.scale(pixelRatio, pixelRatio);
    context.fillStyle = backgroundColor;
    context.fillRect(0, 0, window.innerWidth, window.innerHeight);
    context.fillStyle = textColor;
    context.font = `${fontSize}px ${fontFamily}`;
    context.textBaseline = "top";
    context.letterSpacing = "-0.05em";

    const lines = asciiArt.replace(/\n$/, "").split("\n");
    const textWidths = lines.map((line) => context.measureText(line).width);
    const maxTextWidth = textWidths.length ? Math.max(...textWidths) : 0;
    const totalTextHeight = lineHeight * lines.length;
    const offsetX = Math.max(0, (window.innerWidth - maxTextWidth) / 2);
    const offsetY = Math.max(0, (window.innerHeight - totalTextHeight) / 2);

    let y = offsetY;
    for (const line of lines) {
      context.fillText(line, offsetX, y);
      y += lineHeight;
    }

    const footerTitle = "ByteME";
    const footerCaption = "Made with care (and characters)";
    const footerFontSize = Math.max(14, Math.floor(fontSize * 1.05));
    const footerLineGap = Math.max(8, Math.floor(footerFontSize * 0.4));
    const footerPadding = Math.max(24, Math.floor(window.innerWidth * 0.025));

    context.fillStyle = footerColor;
    context.font = `700 ${footerFontSize}px ${footerFontFamily}`;
    context.textAlign = "right";
    context.textBaseline = "alphabetic";

    const footerRightEdge = window.innerWidth - footerPadding;
    const footerCaptionY = window.innerHeight - footerPadding;
    const footerTitleY = footerCaptionY - footerFontSize - footerLineGap;

    context.fillText(footerTitle, footerRightEdge, footerTitleY);
    context.font = `${footerFontSize}px ${footerFontFamily}`;
    context.fillText(footerCaption, footerRightEdge, footerCaptionY);

    captureCanvas.toBlob(async (blob) => {
      if (!blob) {
        setCameraError("Unable to capture the ASCII image.");
        return;
      }

      const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
      const fileName = `ByteME-${timestamp}.png`;

      try {
        if (window.showSaveFilePicker) {
          const fileHandle = await window.showSaveFilePicker({
            suggestedName: fileName,
            types: [
              {
                description: "PNG Image",
                accept: { "image/png": [".png"] },
              },
            ],
          });

          const writable = await fileHandle.createWritable();
          await writable.write(blob);
          await writable.close();
          return;
        }

        const downloadUrl = URL.createObjectURL(blob);
        try {
          const link = document.createElement("a");
          link.href = downloadUrl;
          link.download = fileName;
          link.rel = "noreferrer";
          link.click();
        } finally {
          window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 0);
        }
      } catch (error) {
        console.error("Capture save failed:", error);
        setCameraError("Could not save the image.");
      }
    }, "image/png");
  };

  const renderAsciiFrame = async (sessionId = cameraSessionRef.current) => {
    if (!cameraActiveRef.current || sessionId !== cameraSessionRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      frameRef.current = requestAnimationFrame(() => renderAsciiFrame(sessionId));
      return;
    }

    if (isProcessingRef.current) {
      frameRef.current = requestAnimationFrame(() => renderAsciiFrame(sessionId));
      return;
    }

    // Keep inference and pixel work bounded; full-resolution processing can block mobile browsers.
    const now = performance.now();
    if (now - lastFrameTimeRef.current < 100) {
      frameRef.current = requestAnimationFrame(() => renderAsciiFrame(sessionId));
      return;
    }
    lastFrameTimeRef.current = now;
    isProcessingRef.current = true;

    try {
      const processingWidth = Math.min(video.videoWidth, 480);
      const processingHeight = Math.max(1, Math.round(processingWidth * video.videoHeight / video.videoWidth));
      if (canvas.width !== processingWidth || canvas.height !== processingHeight) {
        canvas.width = processingWidth;
        canvas.height = processingHeight;
      }

      const context = canvas.getContext("2d", { willReadFrequently: true });
      if (!context) return;

      context.drawImage(video, 0, 0, processingWidth, processingHeight);
      const fullPixelData = context.getImageData(0, 0, processingWidth, processingHeight).data;

      // Run the two AI detectors only periodically and reuse their latest regions between runs.
      detectionFrameRef.current += 1;
      if (detectionFrameRef.current % 4 === 1) {
        const facePolygons = [];
        const handPolygons = [];
        const faceDetector = faceDetectorRef.current;
        const handDetector = handDetectorRef.current;

        if (faceDetector) {
          const faces = await faceDetector.estimateFaces(canvas, { flipHorizontal: false });
          for (const face of faces) {
            const region = createRegionFromDetection(face, processingWidth, processingHeight, 0.85);
            if (region) facePolygons.push(region);
          }
        }

        if (handDetector) {
          const hands = await handDetector.estimateHands(canvas);
          for (const hand of hands) {
            const region = createRegionFromDetection(hand, processingWidth, processingHeight, 0.7);
            if (region) handPolygons.push(region);
          }
        }

        cachedFacePolygonsRef.current = facePolygons;
        cachedHandPolygonsRef.current = handPolygons;
      }

      if (!cameraActiveRef.current || sessionId !== cameraSessionRef.current) return;

      const facePolygons = cachedFacePolygonsRef.current;
      const handPolygons = cachedHandPolygonsRef.current;
      const hasDetections = facePolygons.length > 0 || handPolygons.length > 0;
      const targetColumns = 160;
      const aspectRatio = processingHeight / processingWidth;
      const targetRows = Math.max(1, Math.round(targetColumns * aspectRatio * 0.5));
      let ascii = "";

      for (let row = 0; row < targetRows; row += 1) {
        let line = "";
        const videoRow = Math.min(processingHeight - 1, Math.floor((row / targetRows) * processingHeight));

        for (let col = 0; col < targetColumns; col += 1) {
          const mirroredCol = targetColumns - 1 - col;
          const videoCol = Math.min(processingWidth - 1, Math.floor((mirroredCol / targetColumns) * processingWidth));
          const isFacePixel = facePolygons.some((polygon) => isPointInPolygon(videoCol, videoRow, polygon));
          const isHandPixel = handPolygons.some((polygon) => isPointInPolygon(videoCol, videoRow, polygon));
          const isHumanPixel = !hasDetections || isFacePixel || isHandPixel;

          if (!isHumanPixel) {
            line += " ";
            continue;
          }

          const pixelIndex = (videoRow * processingWidth + videoCol) * 4;
          const red = fullPixelData[pixelIndex];
          const green = fullPixelData[pixelIndex + 1];
          const blue = fullPixelData[pixelIndex + 2];
          const brightness = (red * 0.299 + green * 0.587 + blue * 0.114) / 255;
          const paletteIndex = Math.min(
            ASCII_PALETTE.length - 1,
            Math.floor((1 - brightness) * (ASCII_PALETTE.length - 1)),
          );
          line += ASCII_PALETTE[paletteIndex];
        }

        ascii += line + "\n";
      }

      if (ascii.trim()) {
        lastAsciiRef.current = ascii;
        setAsciiArt(ascii);
      } else if (lastAsciiRef.current) {
        setAsciiArt(lastAsciiRef.current);
      }
    } catch (error) {
      console.error("Camera frame processing failed:", error);
    } finally {
      isProcessingRef.current = false;
      // Always schedule the next frame, including after a failed draw/inference call.
      if (cameraActiveRef.current && sessionId === cameraSessionRef.current) {
        frameRef.current = requestAnimationFrame(() => renderAsciiFrame(sessionId));
      }
    }
  };

  const startCamera = async () => {
    if (isCameraStartingRef.current) {
      return;
    }

    isCameraStartingRef.current = true;
    releaseCamera();

    try {
      setCameraError("");
      setCameraState("starting");

      if (!window.isSecureContext) {
        throw new Error("Camera access requires a secure connection. Open ByteME over HTTPS or localhost.");
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("This browser does not support camera access. Try the latest version of Chrome, Safari, or Firefox.");
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "user" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });

      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) {
        throw new Error("The camera preview could not be initialized. Please reload the page.");
      }

      video.srcObject = stream;
      await video.play();

      cameraActiveRef.current = true;
      setCameraState("live");
      setCameraError("");
      setAsciiArt("Camera connected. Preparing your ASCII portrait...");

      const sessionId = cameraSessionRef.current;
      frameRef.current = requestAnimationFrame(() => renderAsciiFrame(sessionId));
    } catch (error) {
      releaseCamera();

      const messages = {
        NotAllowedError: "Camera permission was denied. Allow camera access for this site in your browser settings, then try again.",
        NotFoundError: "No camera was found. Connect or enable a camera and try again.",
        NotReadableError: "Your camera is already in use or could not be started. Close other apps using it and try again.",
        OverconstrainedError: "The selected camera does not support the requested settings. Try another camera.",
        SecurityError: "Camera access is blocked by the browser. Open ByteME over HTTPS or localhost.",
        AbortError: "The camera start was interrupted. Please try again.",
      };

      setCameraState("error");
      setCameraError(messages[error?.name] || error?.message || "Camera access could not be started. Check your browser permissions and try again.");
      setAsciiArt("Camera unavailable. Check the message below and try again.");
      console.error("Camera start failed:", error);
    } finally {
      isCameraStartingRef.current = false;
    }
  };

  useEffect(() => {
    let cancelled = false;

    const loadModels = async () => {
      try {
        try {
          const webglAvailable = await tf.setBackend("webgl");
          if (!webglAvailable) {
            await tf.setBackend("cpu");
          }
        } catch {
          await tf.setBackend("cpu");
        }

        await tf.ready();

        const [faceResult, handResult] = await Promise.allSettled([
          faceLandmarksDetection.createDetector(
            faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
            {
              runtime: "tfjs",
              refineLandmarks: true,
            },
          ),
          handPoseDetection.createDetector(
            handPoseDetection.SupportedModels.MediaPipeHands,
            {
              runtime: "tfjs",
              modelType: "full",
            },
          ),
        ]);

        if (cancelled) {
          if (faceResult.status === "fulfilled") faceResult.value?.dispose?.();
          if (handResult.status === "fulfilled") handResult.value?.dispose?.();
          return;
        }

        if (faceResult.status === "fulfilled") {
          faceDetectorRef.current = faceResult.value;
          console.log("Face detector loaded successfully");
        } else {
          console.error("Failed to load face detector:", faceResult.reason);
        }

        if (handResult.status === "fulfilled") {
          handDetectorRef.current = handResult.value;
          console.log("Hand detector loaded successfully");
        } else {
          console.error("Failed to load hand detector:", handResult.reason);
        }

        if (faceDetectorRef.current || handDetectorRef.current) {
          setAsciiArt("AI models ready. Click START CAMERA to begin.");
        } else {
          setAsciiArt("AI detection is unavailable. The camera can still render a full-frame ASCII image.");
        }
      } catch (error) {
        console.error("Failed to initialize camera models:", error);
        if (!cancelled) {
          setAsciiArt("AI models could not load. The camera can still render a full-frame ASCII image.");
        }
      }
    };

    loadModels();

    return () => {
      cancelled = true;
      releaseCamera();
      faceDetectorRef.current?.dispose?.();
      faceDetectorRef.current = null;
      handDetectorRef.current?.dispose?.();
      handDetectorRef.current = null;
    };
  }, []);

  return (
    <main className="camera-shell">
      <section className="camera-stage">
        <video ref={videoRef} autoPlay muted playsInline className="camera-source" />
        <canvas ref={canvasRef} className="camera-canvas" aria-hidden="true" />
        <pre className="ascii-view" aria-live="polite" aria-label="Live ASCII camera feed">
          {asciiArt}
        </pre>
        {cameraState !== "live" && <div className="camera-placeholder">Camera Disabled</div>}

        <header className="camera-topbar">
          <div>
            <p className="eyebrow">ByteME</p>
            <p className="camera-title">ASCII Photobooth</p>
          </div>

          <div className="camera-actions">
            <button className="button primary" type="button" onClick={startCamera} disabled={cameraState === "starting"}>
              {cameraState === "starting" ? "Starting..." : cameraState === "live" ? "Restart" : "Start camera"}
            </button>
            {cameraState === "live" && (
              <button className="button secondary" type="button" onClick={stopCamera}>
                Stop
              </button>
            )}
          </div>
        </header>

        <div className="camera-bottom">
          <div className="camera-bottom-row">
            <p className="camera-status" data-state={cameraState}>
              {cameraState === "live" && "Camera is live."}
              {cameraState === "starting" && "Requesting camera access..."}
              {cameraState === "unsupported" && "Live camera is not supported in this browser."}
              {cameraState === "error" && cameraError}
              {cameraState === "idle" && "Camera is idle."}
            </p>

            <button
              className="button capture-button"
              type="button"
              onClick={capturePicture}
              aria-label="Capture picture"
              title="Capture picture"
            >
              <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
                <path d="M9 3.75 7.59 5.5H5.5A2.5 2.5 0 0 0 3 8v8A2.5 2.5 0 0 0 5.5 18.5h13A2.5 2.5 0 0 0 21 16V8a2.5 2.5 0 0 0-2.5-2.5h-2.09L15 3.75H9Zm3 11.5A3.25 3.25 0 1 1 12 8a3.25 3.25 0 0 1 0 6.5Zm0-1.75A1.5 1.5 0 1 0 12 10.5a1.5 1.5 0 0 0 0 3Z" />
              </svg>
            </button>

            <p className="camera-hint">Made with care (and characters)</p>
          </div>
        </div>
      </section>
    </main>
  );
}
