import React, { useState, useRef, useEffect } from "react";

const API_URL = "http://localhost:5000";

const ASLFingerspellingDemo = () => {
  const [isRecording, setIsRecording] = useState(false);
  const [currentLetter, setCurrentLetter] = useState("");
  const [currentWord, setCurrentWord] = useState("");
  const [sentence, setSentence] = useState("");
  const [confidence, setConfidence] = useState(0);
  const [bufferSize, setBufferSize] = useState(0);
  const [handDetected, setHandDetected] = useState(false);
  
  const [showPredictions, setShowPredictions] = useState(false);
  const [predictions, setPredictions] = useState([]);
  const [isWaitingForSelection, setIsWaitingForSelection] = useState(false);
  const [detectionFailed, setDetectionFailed] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  
  const [debugInfo, setDebugInfo] = useState("");

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const animationRef = useRef(null);
  const isRecordingRef = useRef(false);
  const isWaitingRef = useRef(false);

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          width: 640,
          height: 480,
          facingMode: "user"
        },
      });
      videoRef.current.srcObject = stream;
      videoRef.current.play();
      
      isRecordingRef.current = true;
      setIsRecording(true);
      
      startDetectionLoop();
    } catch (error) {
      alert("Cannot access webcam: " + error.message);
    }
  };

  const stopWebcam = () => {
    isRecordingRef.current = false;
    setIsRecording(false);
    
    if (videoRef.current?.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((t) => t.stop());
      videoRef.current.srcObject = null;
    }
    
    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
    }
  };

  const sendFrameToBackend = async () => {
    if (isWaitingRef.current) {
      return;
    }

    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");

    if (!videoRef.current || videoRef.current.readyState < 2) {
      return;
    }

    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.85)
    );

    const form = new FormData();
    form.append("frame", blob, "frame.jpg");

    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: form,
      });

      if (!res.ok) {
        console.error(`[ERROR] HTTP ${res.status}`);
        return;
      }

      const data = await res.json();

      if (data.error) {
        console.error("[API ERROR]", data.error);
        return;
      }

      setCurrentLetter(data.letter || "");
      setConfidence(data.confidence || 0);
      setBufferSize(data.buffer_size || 0);
      setHandDetected(data.hand_detected || false);
      
      setDebugInfo(`Hand: ${data.hand_detected ? 'YES' : 'NO'} | Buffer: ${data.buffer_size}/10`);

      // XỬ LÝ DETECTION FAILED
      if (data.detection_failed) {
        setDetectionFailed(true);
        setErrorMessage(data.error_message || "Không phát hiện được chữ cái");
        setTimeout(() => {
          setDetectionFailed(false);
          setErrorMessage("");
        }, 3000);
        return;
      }

      if (data.predictions && data.predictions.length > 0 && data.waiting_for_selection) {
        console.log("[PREDICTIONS RECEIVED]", data.predictions);
        setPredictions(data.predictions);
        setShowPredictions(true);
        setIsWaitingForSelection(true);
        isWaitingRef.current = true;
      }

    } catch (err) {
      console.error("[NETWORK ERROR]", err);
    }
  };

  const startDetectionLoop = () => {
    const loop = async () => {
      if (!isRecordingRef.current) {
        return;
      }

      await sendFrameToBackend();

      setTimeout(() => {
        animationRef.current = requestAnimationFrame(loop);
      }, 100);
    };
    
    loop();
  };

  const selectPrediction = async (word) => {
    try {
      console.log("SELECTING:", word);
      
      const buttons = document.querySelectorAll('button');
      buttons.forEach(btn => btn.disabled = true);
      
      const res = await fetch(`${API_URL}/select_word`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ word }),
      });

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }

      const data = await res.json();
      console.log("SELECTED:", data);
      
      // ĐỐI VỚI current_word: KHÔNG XỬ LÝ, CHỈ HIỂN THỊ GIÁ TRỊ TỪ BACKEND
      setCurrentWord(data.current_word || "");
      setCurrentLetter("");
      setConfidence(0);
      setBufferSize(0);
      setShowPredictions(false);
      setPredictions([]);
      setIsWaitingForSelection(false);
      isWaitingRef.current = false;
      
      buttons.forEach(btn => btn.disabled = false);
      
      console.log("Resumed detection");
      
    } catch (err) {
      console.error("Error selecting word:", err);
      alert("Lỗi khi chọn từ: " + err.message);
    }
  };

  const rejectPredictions = async () => {
    try {
      console.log("REJECTING predictions...");
      
      const res = await fetch(`${API_URL}/reject_predictions`, { 
        method: "POST",
        headers: { "Content-Type": "application/json" }
      });
      
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      
      console.log("REJECTED, continuing...");
      
      setShowPredictions(false);
      setPredictions([]);
      setIsWaitingForSelection(false);
      isWaitingRef.current = false;
      setCurrentLetter("");
      setConfidence(0);
      setBufferSize(0);
      
    } catch (err) {
      console.error("Error rejecting:", err);
      alert("Lỗi khi bỏ qua: " + err.message);
    }
  };

  const handleFinishWord = async () => {
    if (!currentWord.trim()) return;
    
    try {
      const res = await fetch(`${API_URL}/finish_word`, {
        method: "POST",
        headers: { "Content-Type": "application/json" }
      });
      const data = await res.json();
      if (data.status === "ok") {
        setSentence(data.sentence);
        setCurrentWord("");
        setCurrentLetter("");
        setConfidence(0);
        setBufferSize(0);
      }
    } catch (err) {
      console.error("Error finishing word:", err);
    }
  };

  const handleReset = async () => {
    try {
      await fetch(`${API_URL}/reset`, { method: "POST" });
      setSentence("");
      setCurrentLetter("");
      setCurrentWord("");
      setConfidence(0);
      setBufferSize(0);
      setHandDetected(false);
      setShowPredictions(false);
      setPredictions([]);
      setIsWaitingForSelection(false);
      isWaitingRef.current = false;
      setDetectionFailed(false);
      setErrorMessage("");
    } catch (err) {
      console.error("Reset error:", err);
    }
  };

  const handleCopyText = () => {
    if (sentence) {
      navigator.clipboard.writeText(sentence);
      alert("Đã copy vào clipboard!");
    }
  };

  useEffect(() => {
    return () => stopWebcam();
  }, []);

  return (
    <div style={{ 
      minHeight: "100vh", 
      background: "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
      padding: "2rem"
    }}>
      <div style={{ maxWidth: "1400px", margin: "0 auto" }}>
        <div style={{ textAlign: "center", marginBottom: "2rem", color: "white" }}>
          <h1 style={{ fontSize: "2.5rem", fontWeight: "bold", marginBottom: "0.5rem" }}>
            VSL Fingerspelling Recognition
          </h1>
          <p style={{ fontSize: "1.1rem", opacity: 0.9 }}>
            Real-time Vietnamese Sign Language Detection
          </p>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "2rem" }}>
          <div style={{ 
            background: "white", 
            borderRadius: "16px", 
            padding: "1.5rem",
            boxShadow: "0 8px 32px rgba(0,0,0,0.1)"
          }}>
            <h2 style={{ marginBottom: "1rem", color: "#1e293b", fontSize: "1.5rem" }}>
              Video Feed
            </h2>

            <div style={{ position: "relative", background: "#000", borderRadius: "12px", overflow: "hidden" }}>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                style={{ width: "100%", display: "block" }}
              />

              <canvas
                ref={canvasRef}
                width="640"
                height="480"
                style={{ display: "none" }}
              />

              {currentLetter && !isWaitingForSelection && !detectionFailed && (
                <div style={{
                  position: "absolute",
                  top: "1rem",
                  right: "1rem",
                  background: "rgba(34, 197, 94, 0.95)",
                  color: "white",
                  padding: "1rem 2rem",
                  borderRadius: "16px",
                  fontSize: "3.5rem",
                  fontWeight: "bold",
                  boxShadow: "0 8px 24px rgba(34, 197, 94, 0.4)",
                  border: "3px solid rgba(255, 255, 255, 0.3)"
                }}>
                  {currentLetter.toUpperCase()}
                </div>
              )}

              {isWaitingForSelection && (
                <div style={{
                  position: "absolute",
                  top: "50%",
                  left: "50%",
                  transform: "translate(-50%, -50%)",
                  background: "rgba(251, 191, 36, 0.95)",
                  color: "white",
                  padding: "2rem 3rem",
                  borderRadius: "20px",
                  fontSize: "1.5rem",
                  fontWeight: "bold",
                  boxShadow: "0 8px 32px rgba(0,0,0,0.5)",
                  textAlign: "center",
                  border: "4px solid white"
                }}>
                  PAUSED<br/>
                  <span style={{ fontSize: "1rem", fontWeight: "normal" }}>
                    Chọn chữ cái để tiếp tục
                  </span>
                </div>
              )}

              {detectionFailed && (
                <div style={{
                  position: "absolute",
                  top: "50%",
                  left: "50%",
                  transform: "translate(-50%, -50%)",
                  background: "rgba(239, 68, 68, 0.95)",
                  color: "white",
                  padding: "2rem 3rem",
                  borderRadius: "20px",
                  fontSize: "1.2rem",
                  fontWeight: "bold",
                  boxShadow: "0 8px 32px rgba(0,0,0,0.5)",
                  textAlign: "center",
                  border: "4px solid white",
                  maxWidth: "80%"
                }}>
                  ❌ KHÔNG PHÁT HIỆN<br/>
                  <span style={{ fontSize: "1rem", fontWeight: "normal", marginTop: "0.5rem", display: "block" }}>
                    {errorMessage || "Vui lòng hạ tay và thao tác lại"}
                  </span>
                </div>
              )}

              <div style={{
                position: "absolute",
                bottom: "1rem",
                left: "1rem",
                background: isWaitingForSelection 
                  ? "rgba(251, 191, 36, 0.95)" 
                  : handDetected 
                    ? "rgba(34, 197, 94, 0.95)" 
                    : "rgba(239, 68, 68, 0.95)",
                color: "white",
                padding: "0.75rem 1.25rem",
                borderRadius: "12px",
                fontSize: "1rem",
                display: "flex",
                alignItems: "center",
                gap: "0.5rem",
                fontWeight: "600",
                boxShadow: "0 4px 12px rgba(0,0,0,0.3)"
              }}>
                {isWaitingForSelection
                  ? "Paused"
                  : handDetected 
                    ? `Detecting (${bufferSize}/10)` 
                    : isRecording 
                      ? "Show hand" 
                      : "Stopped"}
              </div>

              {confidence > 0 && !isWaitingForSelection && !detectionFailed && (
                <div style={{
                  position: "absolute",
                  bottom: "1rem",
                  right: "1rem",
                  background: "rgba(59, 130, 246, 0.95)",
                  color: "white",
                  padding: "0.75rem 1.25rem",
                  borderRadius: "12px",
                  fontSize: "1rem",
                  fontWeight: "600",
                  boxShadow: "0 4px 12px rgba(0,0,0,0.3)"
                }}>
                  {(confidence * 100).toFixed(1)}%
                </div>
              )}
            </div>

            <div style={{ display: "flex", gap: "0.75rem", marginTop: "1rem" }}>
              {!isRecording ? (
                <button 
                  onClick={startWebcam}
                  style={{
                    flex: 1,
                    padding: "1rem",
                    background: "#22c55e",
                    color: "white",
                    border: "none",
                    borderRadius: "12px",
                    fontWeight: "bold",
                    cursor: "pointer",
                    fontSize: "1rem",
                    transition: "all 0.2s"
                  }}
                  onMouseEnter={(e) => e.currentTarget.style.background = "#16a34a"}
                  onMouseLeave={(e) => e.currentTarget.style.background = "#22c55e"}
                >
                  Start Camera
                </button>
              ) : (
                <button 
                  onClick={stopWebcam}
                  style={{
                    flex: 1,
                    padding: "1rem",
                    background: "#ef4444",
                    color: "white",
                    border: "none",
                    borderRadius: "12px",
                    fontWeight: "bold",
                    cursor: "pointer",
                    fontSize: "1rem",
                    transition: "all 0.2s"
                  }}
                  onMouseEnter={(e) => e.currentTarget.style.background = "#dc2626"}
                  onMouseLeave={(e) => e.currentTarget.style.background = "#ef4444"}
                >
                  Stop Camera
                </button>
              )}

              <button 
                onClick={handleReset}
                style={{
                  padding: "1rem 1.5rem",
                  background: "#64748b",
                  color: "white",
                  border: "none",
                  borderRadius: "12px",
                  fontWeight: "bold",
                  cursor: "pointer",
                  transition: "all 0.2s"
                }}
                onMouseEnter={(e) => e.currentTarget.style.background = "#475569"}
                onMouseLeave={(e) => e.currentTarget.style.background = "#64748b"}
              >
                Reset
              </button>
            </div>
          </div>

          <div style={{ 
            background: "white", 
            borderRadius: "16px", 
            padding: "1.5rem",
            boxShadow: "0 8px 32px rgba(0,0,0,0.1)",
            display: "flex",
            flexDirection: "column"
          }}>
            <h2 style={{ marginBottom: "1rem", color: "#1e293b", fontSize: "1.5rem" }}>
              Detected Output
            </h2>

            <div style={{ 
              background: "#f1f5f9", 
              padding: "1.25rem", 
              borderRadius: "12px", 
              marginBottom: "1rem",
              border: "2px solid #e2e8f0"
            }}>
              <div style={{ fontSize: "0.875rem", color: "#64748b", marginBottom: "0.5rem", fontWeight: "600" }}>
                Đang đánh vần:
              </div>
              <div style={{ fontSize: "2rem", fontWeight: "bold", color: "#1e293b", minHeight: "2.5rem" }}>
                {currentWord ? currentWord.toLowerCase() : <span style={{ color: "#cbd5e1" }}>[chưa có...]</span>}
              </div>
            </div>

            {showPredictions && predictions.length > 0 && (
              <div style={{ 
                background: "linear-gradient(135deg, #fef3c7 0%, #fde68a 100%)", 
                padding: "1.5rem", 
                borderRadius: "16px", 
                marginBottom: "1rem",
                border: "4px solid #f59e0b",
                boxShadow: "0 8px 24px rgba(245, 158, 11, 0.3)"
              }}>
                <div style={{ 
                  fontSize: "1.4rem", 
                  fontWeight: "bold", 
                  color: "#92400e", 
                  marginBottom: "1.25rem",
                  textAlign: "center",
                  textTransform: "uppercase",
                  letterSpacing: "0.05em"
                }}>
                  CHỌN CHỮ CÁI
                </div>
                
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem", marginBottom: "1rem" }}>
                  {predictions.map((item, idx) => (
                    <button
                      key={idx}
                      onClick={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        selectPrediction(item.word);
                      }}
                      style={{
                        padding: "1.5rem",
                        background: idx === 0 
                          ? "linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%)" 
                          : "white",
                        border: `3px solid ${idx === 0 ? "#d97706" : "#fbbf24"}`,
                        borderRadius: "16px",
                        cursor: "pointer",
                        textAlign: "center",
                        display: "flex",
                        flexDirection: "column",
                        alignItems: "center",
                        justifyContent: "center",
                        transition: "all 0.2s",
                        fontSize: "1.75rem",
                        fontWeight: "bold",
                        minHeight: "120px",
                        boxShadow: idx === 0 
                          ? "0 6px 20px rgba(251, 191, 36, 0.5)" 
                          : "0 2px 8px rgba(0,0,0,0.1)"
                      }}
                      onMouseEnter={(e) => {
                        e.currentTarget.style.background = "linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%)";
                        e.currentTarget.style.transform = "scale(1.05) translateY(-2px)";
                        e.currentTarget.style.boxShadow = "0 8px 24px rgba(251, 191, 36, 0.6)";
                      }}
                      onMouseLeave={(e) => {
                        e.currentTarget.style.background = idx === 0 
                          ? "linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%)" 
                          : "white";
                        e.currentTarget.style.transform = "scale(1)";
                        e.currentTarget.style.boxShadow = idx === 0 
                          ? "0 6px 20px rgba(251, 191, 36, 0.5)" 
                          : "0 2px 8px rgba(0,0,0,0.1)";
                      }}
                    >
                      <span style={{ fontSize: "3rem", marginBottom: "0.5rem" }}>
                        {item.word.toLowerCase()}
                      </span>
                      <span style={{ 
                        fontSize: "0.875rem", 
                        color: "#78716c",
                        fontWeight: "600",
                        background: "rgba(255, 255, 255, 0.8)",
                        padding: "0.25rem 0.75rem",
                        borderRadius: "8px"
                      }}>
                        {(item.confidence * 100).toFixed(0)}%
                      </span>
                    </button>
                  ))}
                </div>

                <button
                  onClick={rejectPredictions}
                  style={{
                    width: "100%",
                    padding: "1rem",
                    background: "#ef4444",
                    color: "white",
                    border: "none",
                    borderRadius: "12px",
                    fontWeight: "bold",
                    cursor: "pointer",
                    fontSize: "1rem",
                    transition: "all 0.2s"
                  }}
                  onMouseEnter={(e) => {
                    e.currentTarget.style.background = "#dc2626";
                    e.currentTarget.style.transform = "scale(1.02)";
                  }}
                  onMouseLeave={(e) => {
                    e.currentTarget.style.background = "#ef4444";
                    e.currentTarget.style.transform = "scale(1)";
                  }}
                >
                  Bỏ qua, tiếp tục đánh vần
                </button>
              </div>
            )}

            <div style={{ 
              background: "linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%)", 
              padding: "1.5rem", 
              borderRadius: "12px", 
              marginBottom: "1rem",
              flex: 1,
              minHeight: "180px",
              border: "2px solid #93c5fd"
            }}>
              <div style={{ 
                fontSize: "0.875rem", 
                color: "#1e40af", 
                marginBottom: "0.75rem",
                fontWeight: "600",
                textTransform: "uppercase",
                letterSpacing: "0.05em"
              }}>
                Câu hoàn chỉnh:
              </div>
              {sentence ? (
                <div style={{ 
                  fontSize: "1.5rem", 
                  color: "#1e293b", 
                  lineHeight: "1.8",
                  fontWeight: "500"
                }}>
                  {sentence}
                </div>
              ) : (
                <div style={{ 
                  textAlign: "center", 
                  color: "#94a3b8", 
                  paddingTop: "3rem",
                  fontSize: "1.1rem"
                }}>
                  <p>Các từ đã hoàn thành sẽ hiển thị ở đây</p>
                </div>
              )}
            </div>

            <div style={{ 
              display: "grid", 
              gridTemplateColumns: "1fr 1fr 1fr", 
              gap: "1rem",
              marginBottom: "1rem"
            }}>
              <div style={{ 
                background: "#f1f5f9", 
                padding: "1rem", 
                borderRadius: "12px",
                textAlign: "center",
                border: "2px solid #e2e8f0"
              }}>
                <div style={{ fontSize: "0.75rem", color: "#64748b", marginBottom: "0.25rem", fontWeight: "600" }}>
                  Số từ
                </div>
                <div style={{ fontSize: "2rem", fontWeight: "bold", color: "#1e293b" }}>
                  {sentence ? sentence.split(' ').filter(w => w).length : 0}
                </div>
              </div>

              <div style={{ 
                background: "#f1f5f9", 
                padding: "1rem", 
                borderRadius: "12px",
                textAlign: "center",
                border: "2px solid #e2e8f0"
              }}>
                <div style={{ fontSize: "0.75rem", color: "#64748b", marginBottom: "0.25rem", fontWeight: "600" }}>
                  Buffer
                </div>
                <div style={{ fontSize: "2rem", fontWeight: "bold", color: "#1e293b" }}>
                  {bufferSize}/10
                </div>
              </div>

              <div style={{ 
                background: "#f1f5f9", 
                padding: "1rem", 
                borderRadius: "12px",
                textAlign: "center",
                border: "2px solid #e2e8f0"
              }}>
                <div style={{ fontSize: "0.75rem", color: "#64748b", marginBottom: "0.25rem", fontWeight: "600" }}>
                  Chữ cái
                </div>
                <div style={{ fontSize: "2rem", fontWeight: "bold", color: "#1e293b" }}>
                  {currentLetter?.toUpperCase() || "-"}
                </div>
              </div>
            </div>

            <div style={{ display: "flex", gap: "1rem", marginBottom: "1rem" }}>
              <button
                disabled={!currentWord || isWaitingForSelection}
                onClick={handleFinishWord}
                style={{
                  flex: 1,
                  padding: "1.25rem",
                  background: (currentWord && !isWaitingForSelection) ? "#10b981" : "#e2e8f0",
                  color: (currentWord && !isWaitingForSelection) ? "white" : "#94a3b8",
                  border: "none",
                  borderRadius: "12px",
                  fontWeight: "bold",
                  cursor: (currentWord && !isWaitingForSelection) ? "pointer" : "not-allowed",
                  fontSize: "1.1rem",
                  transition: "all 0.2s"
                }}
                onMouseEnter={(e) => {
                  if (currentWord && !isWaitingForSelection) {
                    e.currentTarget.style.background = "#059669";
                    e.currentTarget.style.transform = "scale(1.02)";
                  }
                }}
                onMouseLeave={(e) => {
                  if (currentWord && !isWaitingForSelection) {
                    e.currentTarget.style.background = "#10b981";
                    e.currentTarget.style.transform = "scale(1)";
                  }
                }}
              >
                Hoàn thành từ này
              </button>
            </div>

            <div style={{ display: "flex", gap: "1rem" }}>
              <button
                disabled={!sentence}
                style={{
                  flex: 1,
                  padding: "1rem",
                  background: sentence ? "#3b82f6" : "#e2e8f0",
                  color: sentence ? "white" : "#94a3b8",
                  border: "none",
                  borderRadius: "12px",
                  fontWeight: "bold",
                  cursor: sentence ? "pointer" : "not-allowed",
                  fontSize: "1rem",
                  transition: "all 0.2s"
                }}
                onClick={handleCopyText}
                onMouseEnter={(e) => {
                  if (sentence) e.currentTarget.style.background = "#2563eb";
                }}
                onMouseLeave={(e) => {
                  if (sentence) e.currentTarget.style.background = "#3b82f6";
                }}
              >
                Copy Text
              </button>

              <button 
                onClick={handleReset}
                style={{
                  flex: 1,
                  padding: "1rem",
                  background: "#64748b",
                  color: "white",
                  border: "none",
                  borderRadius: "12px",
                  fontWeight: "bold",
                  cursor: "pointer",
                  fontSize: "1rem",
                  transition: "all 0.2s"
                }}
                onMouseEnter={(e) => e.currentTarget.style.background = "#475569"}
                onMouseLeave={(e) => e.currentTarget.style.background = "#64748b"}
              >
                Clear All
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ASLFingerspellingDemo;