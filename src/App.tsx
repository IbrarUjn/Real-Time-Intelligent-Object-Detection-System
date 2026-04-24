/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { 
  Camera, 
  CameraOff, 
  Activity, 
  BarChart3, 
  History, 
  AlertCircle, 
  Zap, 
  Layout, 
  Crosshair,
  ShieldCheck,
  Cpu
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';

// --- Types ---
interface Detection {
  bbox: [number, number, number, number];
  class: string;
  score: number;
}

interface FrameStats {
  timestamp: number;
  detections: number;
  highestConfidence: number;
  fps: number;
}

// --- Constants ---
const CONFIDENCE_THRESHOLD = 0.5;
const MAX_HISTORY_ITEMS = 10;
const DRAW_COLORS = [
  '#10b981', // emerald
  '#06b6d4', // cyan
  '#f59e0b', // amber
  '#a855f7', // purple
  '#ec4899', // pink
];

export default function App() {
  // Refs
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const modelRef = useRef<cocoSsd.ObjectDetection | null>(null);
  const requestRef = useRef<number>(null);
  const lastTimeRef = useRef<number>(0);

  // State
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [history, setHistory] = useState<FrameStats[]>([]);
  const [totalObjectsSeen, setTotalObjectsSeen] = useState(0);

  // Initialize Model
  useEffect(() => {
    async function loadModel() {
      try {
        setIsModelLoading(true);
        await tf.ready();
        const model = await cocoSsd.load({
          base: 'lite_mobilenet_v2' // Faster for browser
        });
        modelRef.current = model;
        setIsModelLoading(false);
      } catch (err) {
        console.error('Failed to load model:', err);
        setError('Engine failure: Could not initialize AI model.');
        setIsModelLoading(false);
      }
    }
    loadModel();
  }, []);

  // Camera Management
  const startCamera = async () => {
    try {
      setError(null);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false,
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current?.play();
          setIsCameraActive(true);
        };
      }
    } catch (err) {
      console.error('Camera access denied:', err);
      setError('Signal Lost: Camera access was denied or unavailable.');
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(track => track.stop());
      videoRef.current.srcObject = null;
    }
    setIsCameraActive(false);
    setDetections([]);
    if (requestRef.current) cancelAnimationFrame(requestRef.current);
  };

  // Detection Loop
  const detectFrame = useCallback(async (time: number) => {
    if (!videoRef.current || !canvasRef.current || !modelRef.current) return;

    // Calculate FPS
    const delta = time - lastTimeRef.current;
    if (delta > 0) {
      setFps(Math.round(1000 / delta));
    }
    lastTimeRef.current = time;

    // Run Detection
    if (videoRef.current.readyState === 4) {
      const predictions = await modelRef.current.detect(videoRef.current);
      const filtered = predictions.filter(p => p.score > CONFIDENCE_THRESHOLD);
      
      setDetections(filtered);
      
      // Update History
      if (filtered.length > 0) {
        const highest = Math.max(...filtered.map(p => p.score));
        const newStat: FrameStats = {
          timestamp: Date.now(),
          detections: filtered.length,
          highestConfidence: highest,
          fps: Math.round(1000 / delta)
        };
        
        setHistory(prev => [newStat, ...prev].slice(0, MAX_HISTORY_ITEMS));
        setTotalObjectsSeen(prev => prev + filtered.length);
      }

      // Draw
      drawDetections(filtered);
    }

    requestRef.current = requestAnimationFrame(detectFrame);
  }, []);

  useEffect(() => {
    if (isCameraActive) {
      requestRef.current = requestAnimationFrame(detectFrame);
    }
    return () => {
      if (requestRef.current) cancelAnimationFrame(requestRef.current);
    };
  }, [isCameraActive, detectFrame]);

  const drawDetections = (detections: Detection[]) => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx || !canvasRef.current || !videoRef.current) return;

    const { width, height } = videoRef.current.getBoundingClientRect();
    canvasRef.current.width = width;
    canvasRef.current.height = height;

    ctx.clearRect(0, 0, width, height);

    // Find highest confidence to highlight
    const maxScore = detections.length > 0 ? Math.max(...detections.map(d => d.score)) : 0;

    detections.forEach((det, i) => {
      const [x, y, w, h] = det.bbox;
      const color = DRAW_COLORS[i % DRAW_COLORS.length];
      const isHighest = det.score === maxScore && detections.length > 0;

      // Box
      ctx.strokeStyle = color;
      ctx.lineWidth = isHighest ? 3 : 1;
      ctx.setLineDash([]);
      ctx.strokeRect(x, y, w, h);

      // Label background
      ctx.fillStyle = color;
      const label = `${det.class.toUpperCase()} : ${det.score.toFixed(2)}`;
      
      ctx.font = 'bold 10px Inter, sans-serif';
      const textMetrics = ctx.measureText(label);
      const padding = 6;
      ctx.fillRect(x, y, textMetrics.width + padding * 2, 20);

      // Label text
      ctx.fillStyle = '#000000';
      ctx.fillText(label, x + padding, y + 14);

      if (isHighest) {
        // Corner accents
        const cornerSize = 10;
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        
        // Top Left
        ctx.beginPath();
        ctx.moveTo(x - 2, y + cornerSize);
        ctx.lineTo(x - 2, y - 2);
        ctx.lineTo(x + cornerSize, y - 2);
        ctx.stroke();

        // Add subtle shadow for highest confidence
        ctx.shadowBlur = 15;
        ctx.shadowColor = color;
      } else {
        ctx.shadowBlur = 0;
      }
    });

    // Reticle/Overlay
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(width / 2, 0);
    ctx.lineTo(width / 2, height);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();
  };

  return (
    <div className="flex flex-col h-screen bg-[#0a0a0c] text-slate-300 font-sans overflow-hidden">
      {/* --- Header Section --- */}
      <header className="h-16 px-8 flex items-center justify-between border-b border-white/10 bg-[#0d0d11] shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-3 h-3 bg-emerald-500 rounded-full animate-pulse shadow-[0_0_8px_#10b981]"></div>
          <h1 className="text-xl font-bold tracking-tight text-white uppercase">
            IntelliDetect <span className="text-emerald-500 font-light italic text-sm ml-2">V2.0.4 PRO</span>
          </h1>
        </div>
        <div className="flex space-x-12">
          <div className="text-center">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-bold">System Latency</p>
            <p className="text-lg font-mono text-emerald-400">{isCameraActive ? Math.max(5, 50 - fps) : 0}ms</p>
          </div>
          <div className="text-center">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-bold">FPS Counter</p>
            <p className="text-lg font-mono text-white">{isCameraActive ? fps.toFixed(1) : '0.0'}</p>
          </div>
          <div className="text-center">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-bold">Status</p>
            <p className={`text-lg font-mono ${isCameraActive ? 'text-blue-400' : 'text-slate-500'}`}>
              {isCameraActive ? 'ACTIVE' : 'STANDBY'}
            </p>
          </div>
        </div>
      </header>

      {/* --- Main Content Area --- */}
      <main className="flex-1 flex overflow-hidden">
        {/* --- Left Section: Vision Interface --- */}
        <section className="flex-[2] flex flex-col p-6 space-y-4 overflow-hidden relative">
          <div className="flex-1 bg-black rounded-lg border border-white/5 relative overflow-hidden flex items-center justify-center">
            
            <video
              ref={videoRef}
              className="absolute inset-0 w-full h-full object-cover opacity-80"
              autoPlay
              muted
              playsInline
            />
            
            <canvas
              ref={canvasRef}
              className="absolute inset-0 w-full h-full z-20 pointer-events-none"
            />

            {/* HUD Overlay Components */}
            {isCameraActive && (
              <>
                {/* HUD Crosshair */}
                <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-32 h-32 border border-white/10 rounded-full flex items-center justify-center pointer-events-none z-10">
                  <div className="w-1 h-1 bg-white/30 rounded-full"></div>
                  <div className="absolute w-12 h-[1px] bg-white/20"></div>
                  <div className="absolute h-12 w-[1px] bg-white/20"></div>
                </div>

                {/* Metadata Overlay */}
                <div className="absolute bottom-4 left-4 font-mono text-[10px] text-slate-500 z-10 uppercase tracking-tighter">
                  ISO: 400 | EXP: 1/60s | F2.8 | 4K_NEURAL_STREAM
                </div>

                {/* Neural Core Label */}
                <div className="absolute bottom-4 right-4 p-2 rounded bg-black/40 backdrop-blur-md border border-white/10 flex flex-col items-end z-10">
                  <div className="flex items-center gap-1.5 text-[9px] font-mono text-slate-400 mb-0.5">
                    <Cpu className="w-3 h-3" />
                    NEURAL CORE ACTIVE
                  </div>
                  <div className="text-[10px] font-mono text-emerald-400 font-bold tracking-widest">MOBILENET_V2_LITE</div>
                </div>
              </>
            )}

            {!isCameraActive && !isModelLoading && (
              <div className="z-10 flex flex-col items-center gap-4 text-slate-500 animate-in fade-in zoom-in duration-500">
                <div className="p-8 rounded-full bg-white/5 border border-white/10 shadow-2xl">
                  <CameraOff className="w-16 h-16 opacity-30" />
                </div>
                <div className="text-center space-y-1">
                  <p className="text-sm font-bold tracking-[0.2em] uppercase text-white">System Standby</p>
                  <p className="text-xs text-slate-500 uppercase tracking-tighter">Optics Disconnected</p>
                </div>
              </div>
            )}

            {isModelLoading && (
              <div className="z-30 absolute inset-0 bg-black/90 flex flex-col items-center justify-center gap-8">
                <div className="relative">
                  <div className="w-20 h-20 border border-emerald-500/20 rounded-full animate-ping"></div>
                  <Zap className="absolute inset-0 m-auto w-10 h-10 text-emerald-500 animate-pulse" />
                </div>
                <div className="flex flex-col items-center gap-3">
                  <p className="font-mono text-xs tracking-[0.3em] text-emerald-500 font-bold uppercase">Calibrating Engines</p>
                  <div className="w-56 h-[1px] bg-white/10 rounded-full overflow-hidden">
                    <motion.div 
                      className="h-full bg-emerald-500 shadow-[0_0_8px_#10b981]"
                      animate={{ width: ["0%", "100%"] }}
                      transition={{ duration: 1.5, repeat: Infinity, ease: "easeInOut" }}
                    />
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Action Grid */}
          <div className="h-16 flex items-center justify-center space-x-6 shrink-0 relative z-10">
            {!isCameraActive ? (
              <button
                onClick={startCamera}
                className="px-10 py-3 bg-emerald-600/10 border border-emerald-500/50 text-emerald-500 rounded uppercase text-xs font-bold tracking-widest hover:bg-emerald-500/20 transition-all active:scale-95 shadow-[0_0_20px_rgba(16,185,129,0.1)]"
              >
                Start Stream
              </button>
            ) : (
              <button
                onClick={stopCamera}
                className="px-10 py-3 bg-red-600/10 border border-red-500/50 text-red-400 rounded uppercase text-xs font-bold tracking-widest hover:bg-red-500/20 transition-all active:scale-95 shadow-[0_0_20px_rgba(239,68,68,0.1)]"
              >
                Terminate Process
              </button>
            )}
          </div>
        </section>

        {/* --- Right Sidebar: Analysis Panel --- */}
        <aside className="w-[380px] border-l border-white/10 bg-[#0d0d11] p-6 flex flex-col space-y-8 overflow-y-auto no-scrollbar shrink-0">
          
          {/* Telemetry Card */}
          <div className="p-5 bg-white/5 border border-white/10 rounded-xl relative overflow-hidden group">
            <div className="absolute top-0 right-0 w-24 h-24 bg-emerald-500/5 blur-2xl rounded-full -mr-12 -mt-12 group-hover:bg-emerald-500/10 transition-colors"></div>
            <h2 className="text-[11px] font-bold uppercase tracking-[0.2em] text-slate-500 mb-6 flex items-center gap-2">
              <Activity className="w-3 h-3" />
              Live Telemetry
            </h2>
            <div className="grid grid-cols-2 gap-6">
              <div className="space-y-1">
                <p className="text-[10px] text-slate-500 uppercase font-bold tracking-tighter">Detected Objects</p>
                <p className="text-3xl font-light text-white font-mono">{detections.length.toString().padStart(2, '0')}</p>
              </div>
              <div className="space-y-1">
                <p className="text-[10px] text-slate-500 uppercase font-bold tracking-tighter">Top Confidence</p>
                <p className="text-3xl font-light text-emerald-400 font-mono">
                  {detections.length > 0 ? (Math.max(...detections.map(d => d.score)) * 100).toFixed(0) : '00'}%
                </p>
              </div>
            </div>
          </div>

          {/* Primary Target Highlight */}
          <div className="space-y-3">
            <h2 className="text-[11px] font-bold uppercase tracking-[0.2em] text-slate-500 flex items-center gap-2">
              <ShieldCheck className="w-3 h-3" />
              Primary Target
            </h2>
            <div className="p-5 border-l-4 border-emerald-500 bg-emerald-500/5 rounded-r-xl shadow-[inset_0_0_20px_rgba(16,185,129,0.02)]">
               <p className="text-[10px] font-bold uppercase tracking-widest text-emerald-500 mb-1">Tracking Locked</p>
               <h3 className="text-xl font-medium text-white tracking-tight uppercase">
                {detections.length > 0 ? detections.sort((a,b) => b.score - a.score)[0].class : 'NO_SIGNAL'}
               </h3>
               <p className="text-[11px] text-slate-400 mt-2 font-mono leading-relaxed">
                Behavior: {detections.length > 0 ? 'Stationary Analytics Active' : 'Waiting for optical input...'}
               </p>
            </div>
          </div>

          {/* Detection History Stream */}
          <div className="flex-1 flex flex-col min-h-0">
            <h2 className="text-[11px] font-bold uppercase tracking-[0.2em] text-slate-500 mb-4 flex items-center gap-2">
              <History className="w-3 h-3" />
              Detection Stream
            </h2>
            <div className="flex-1 space-y-px overflow-y-auto no-scrollbar pr-2">
              <AnimatePresence mode="popLayout">
                {history.length > 0 ? (
                  history.map((item, idx) => (
                    <motion.div
                      key={item.timestamp}
                      initial={{ opacity: 0, x: 20 }}
                      animate={{ opacity: 1 - (idx * 0.1), x: 0 }}
                      exit={{ opacity: 0, scale: 0.95 }}
                      className="flex justify-between items-center py-3 border-b border-white/5 group hover:bg-white/[0.02] px-2 transition-colors rounded"
                    >
                      <div className="flex items-center space-x-3 font-mono text-[11px]">
                         <span className="text-slate-600">
                          {new Date(item.timestamp).toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                         </span>
                         <span className="text-white font-bold tracking-tight uppercase">
                           OBJECTS_F({item.detections})
                         </span>
                      </div>
                      <span className="font-mono text-emerald-500 text-[11px] font-bold">
                        {(item.highestConfidence * 100).toFixed(1)}%
                      </span>
                    </motion.div>
                  ))
                ) : (
                  <div className="text-center py-20 opacity-20 italic text-sm text-slate-400 border border-white/5 rounded-lg border-dashed">
                    Awaiting Signal Acquisition...
                  </div>
                )}
              </AnimatePresence>
            </div>
          </div>

          {/* System Footer Info */}
          <div className="pt-6 border-t border-white/5 space-y-4">
            <div className="text-[9px] font-mono text-slate-600 uppercase tracking-tighter leading-tight">
              COCO-SSD MODEL v2.0.4 | CUDA KERNEL v9.1.2_STABLE | ON_DEVICE_AI_ACTIVE
            </div>
            <div className="flex items-center gap-4 text-slate-700">
              <ShieldCheck className="w-3 h-3" />
              <Crosshair className="w-3 h-3" />
              <Activity className="w-3 h-3" />
            </div>
          </div>
        </aside>
      </main>

      <style dangerouslySetInnerHTML={{ __html: `
        @keyframes scan {
          from { top: -20%; }
          to { top: 120%; }
        }
        .animate-scan {
          animation: scan 4s linear infinite;
        }
        .no-scrollbar::-webkit-scrollbar {
          display: none;
        }
        .no-scrollbar {
          -ms-overflow-style: none;
          scrollbar-width: none;
        }
      `}} />
    </div>
  );
}
