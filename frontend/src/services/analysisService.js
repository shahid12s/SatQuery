import { apiRequest } from './api';
import { isGeoTiffExtension } from '../utils/fileValidation';

export function inferImageType(image) {
  if (!image) return 'Unknown';
  const name = (image.name || '').toLowerCase();
  const isTif = isGeoTiffExtension(image.ext);

  if (name.includes('dfc') || name.includes('_lc_') || name.includes('mask') || name.includes('label')) {
    return 'Classification Raster (GeoTIFF)';
  }
  if (name.includes('s1_') || name.includes('sar') || name.includes('_vv') || name.includes('_vh')) {
    return isTif ? 'Sentinel-1 SAR (GeoTIFF)' : 'Sentinel-1 SAR';
  }
  if (name.includes('s2_') || name.includes('optical')) {
    return isGeoTiffExtension(image.ext) ? 'Sentinel-2 Optical (GeoTIFF)' : 'Sentinel-2 Optical';
  }
  return isTif ? 'Satellite GeoTIFF Raster' : 'Optical Satellite Image';
}

/**
 * Executes real backend Agentic Routing via POST /api/v1/route.
 * Handles 200 OK (completed, failed, needs_clarification) and 503 Service Unavailable
 * (e.g. unconfigured Qwen3-VL) without fabricating outputs.
 */
export async function runAgenticRoute({
  question,
  primaryImage,
  secondaryImage = null,
  baseUrl,
  confidenceThreshold = 0.25,
}) {
  if (!primaryImage?.file) {
    throw new Error('No satellite image is currently loaded.');
  }

  const form = new FormData();
  form.append('image', primaryImage.file);
  form.append('question', question);
  if (secondaryImage?.file) {
    form.append('secondary_image', secondaryImage.file);
  }
  if (confidenceThreshold !== undefined && confidenceThreshold !== null) {
    form.append('confidence_threshold', String(confidenceThreshold));
  }

  let data;
  try {
    data = await apiRequest('/api/v1/route', {
      method: 'POST',
      body: form,
      baseUrl,
      timeoutMs: 180000,
    });
  } catch (err) {
    // If FastAPI returned a structured 503 AgenticRouteResponse (e.g., Qwen unavailable),
    // preserve the real routing metadata and unavailable status from the backend.
    if (err.payload && typeof err.payload === 'object' && 'detected_intent' in err.payload) {
      data = err.payload;
    } else {
      throw err;
    }
  }

  return {
    question: data.question || question,
    status: data.status || (data.success ? 'completed' : 'failed'),
    detectedIntent: data.detected_intent || 'unclear',
    selectedModel: data.selected_model || null,
    reason: data.reason || '',
    modalities: data.modalities || [],
    extractedPrompt: data.extracted_prompt || null,
    answer: data.final_answer || null,
    detections: data.detections || null,
    imageDimensions:
      data.image_width && data.image_height
        ? { width: data.image_width, height: data.image_height }
        : null,
    detectionCount: data.detection_count ?? null,
    overlayPngBase64: data.overlay_png_base64 || null,
    maskPngBase64: data.mask_png_base64 || null,
    percentChanged: data.percent_changed ?? null,
    numRegions: data.num_regions ?? null,
    changeConfidence: data.change_confidence ?? null,
    processingTime: data.processing_time_seconds ?? null,
    error: data.error || null,
    tasks: data.tasks || [],
  };
}

/**
 * Direct bi-temporal change detection via POST /api/v1/change-detection.
 */
export async function runChangeDetection({
  beforeImage,
  afterImage,
  threshold = null,
  includeMask = false,
  baseUrl,
}) {
  if (!beforeImage?.file || !afterImage?.file) {
    throw new Error('Both Before and After images are required for change detection.');
  }

  const form = new FormData();
  form.append('before', beforeImage.file);
  form.append('after', afterImage.file);
  if (threshold !== undefined && threshold !== null) {
    form.append('threshold', String(threshold));
  }
  if (includeMask) {
    form.append('include_mask', 'true');
  }

  return apiRequest('/api/v1/change-detection', {
    method: 'POST',
    body: form,
    baseUrl,
    timeoutMs: 180000,
  });
}
