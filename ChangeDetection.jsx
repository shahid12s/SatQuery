import React, { useState } from "react";

const API_URL = "http://localhost:8001";

export async function detectChanges(beforeFile, afterFile) {
  const form = new FormData();
  form.append("before", beforeFile);
  form.append("after", afterFile);

  let res;

  try {
    res = await fetch(`${API_URL}/api/v1/change-detection`, {
      method: "POST",
      body: form,
    });
  } catch (err) {
    throw new Error("Cannot connect to the change detection server.");
  }

  const data = await res.json();

  if (!res.ok || !data || data.success === false) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }

  return data;
}

export default function ChangeDetection() {
  const [before, setBefore] = useState(null);
  const [after, setAfter] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  async function handleSubmit() {
    if (!before || !after) {
      setError("Please upload both images.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await detectChanges(before, after);
      setResult(response);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const uploadBox = {
    border: "2px dashed #C9C1B3",
    borderRadius: "12px",
    padding: "25px",
    background: "#FAF8F3",
    marginTop: "10px",
    cursor: "pointer",
  };

  return (
    <div style={{
      maxWidth: "850px",
      margin: "20px auto",
      padding: "30px",
      background: "#FFFFFF",
      borderRadius: "16px",
      border: "1px solid #E4DDD0",
    }}>

      <h2 style={{ fontSize: "25px", fontWeight: "600", marginBottom: "8px" }}>
        Change Detection
      </h2>

      <p style={{ color: "#777", marginBottom: "28px" }}>
        Upload two satellite images of the same location to identify changes.
      </p>

      <div style={{ marginBottom: "25px" }}>
        <label style={{ fontWeight: "600" }}>
          Before Image (Earlier)
        </label>

        <div style={uploadBox}>
          <input
            type="file"
            accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
            onChange={(e) => setBefore(e.target.files[0] || null)}
          />

          {before && (
            <p style={{ color: "#47765B", marginTop: "10px" }}>
              Selected: {before.name}
            </p>
          )}
        </div>
      </div>

      <div style={{ marginBottom: "25px" }}>
        <label style={{ fontWeight: "600" }}>
          After Image (Later)
        </label>

        <div style={uploadBox}>
          <input
            type="file"
            accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
            onChange={(e) => setAfter(e.target.files[0] || null)}
          />

          {after && (
            <p style={{ color: "#47765B", marginTop: "10px" }}>
              Selected: {after.name}
            </p>
          )}
        </div>
      </div>

      <button
        onClick={handleSubmit}
        disabled={loading}
        style={{
          background: "#315E4B",
          color: "white",
          padding: "13px 25px",
          borderRadius: "9px",
          border: "none",
          cursor: loading ? "not-allowed" : "pointer",
          fontWeight: "600",
          fontSize: "14px",
          opacity: loading ? 0.7 : 1,
        }}
      >
        {loading ? "Analysing Images..." : "Detect Changes"}
      </button>

      {error && (
        <p style={{ color: "red", marginTop: "20px" }}>{error}</p>
      )}

      {result && (
        <div style={{ marginTop: "30px" }}>
          <h3 style={{ fontSize: "20px", marginBottom: "15px" }}>
            Analysis Results
          </h3>

          {result.overlay_png_base64 && (
            <img
              src={`data:image/png;base64,${result.overlay_png_base64}`}
              alt="Detected changes"
              style={{
                width: "100%",
                borderRadius: "12px",
                border: "1px solid #ddd",
              }}
            />
          )}

          <p style={{ marginTop: "15px" }}>{result.description}</p>

          <ul style={{ lineHeight: "2", marginTop: "12px" }}>
            <li>Confidence: {result.confidence}</li>
            <li>Changed Area: {result.percent_changed}%</li>
            <li>Separate Regions: {result.num_regions}</li>
            <li>Processing Time: {result.processing_time_seconds} seconds</li>
          </ul>
        </div>
      )}
    </div>
  );
}