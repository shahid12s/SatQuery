import { apiRequest } from './api';
import { isGeoTiffExtension } from '../utils/fileValidation';

const OBJECT_KEYWORDS = [
  'detect',
  'find',
  'locate',
  'bounding',
  'box',
  'building',
  'buildings',
  'ship',
  'ships',
  'road',
  'roads',
  'tank',
  'tanks',
  'vehicle',
  'bridge',
  'water body',
  'water bodies',
  'lake',
  'lakes',
  'trees',
  'highlight',
];

const LAND_COVER_KEYWORDS = [
  'land-cover',
  'land cover',
  'percentage',
  'percentages',
  'statistics',
  'raster',
  'dfc',
  'sen12ms',
  'mask',
];

const DESCRIBE_KEYWORDS = [
  'describe',
  'what',
  'explain',
  'summary',
  'summarize',
  'characteristics',
  'terrain',
  'scene',
  'major features',
];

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
    return isTif ? 'Sentinel-2 Optical (GeoTIFF)' : 'Sentinel-2 Optical';
  }
  return isTif ? 'Satellite GeoTIFF Raster' : 'Optical Satellite Image';
}

export function extractDetectionPrompt(question) {
  const lower = (question || '').toLowerCase();
  const candidates = [];
  const labelMap = [
    ['building', 'buildings'],
    ['road', 'roads'],
    ['ship', 'ships'],
    ['water', 'water'],
    ['lake', 'water'],
    ['river', 'water'],
    ['vegetation', 'trees'],
    ['forest', 'trees'],
    ['tree', 'trees'],
    ['storage tank', 'storage tanks'],
    ['vehicle', 'vehicles'],
    ['urban', 'buildings'],
  ];

  for (const [needle, target] of labelMap) {
    if (lower.includes(needle) && !candidates.includes(target)) {
      candidates.push(target);
    }
  }

  return candidates.length > 0 ? candidates.join(', ') : 'buildings, roads, trees, water';
}

export function determineRoutingDecision({ question, uploadMode, primaryImage }) {
  const q = (question || '').toLowerCase();
  const detectedModality = inferImageType(primaryImage);
  const isGeoTiff = primaryImage ? isGeoTiffExtension(primaryImage.ext) : false;

  if (uploadMode === 'change_detection') {
    return {
      selectedAgent: 'Change Detection Agent',
      endpoint: 'Future Temporal Endpoint',
      modality: 'Before + After Image Pair',
      reason: 'Two time-separated images uploaded for comparison.',
      availability: 'pending_integration',
      modelName: 'Change Detection Agent',
    };
  }

  const asksLandCover = LAND_COVER_KEYWORDS.some((kw) => q.includes(kw));
  const asksObjects = OBJECT_KEYWORDS.some((kw) => q.includes(kw));
  const asksDescribe = DESCRIBE_KEYWORDS.some((kw) => q.includes(kw));

  if ((detectedModality.includes('Classification Raster') || (asksLandCover && isGeoTiff)) && !asksObjects) {
    return {
      selectedAgent: 'Land-Cover Raster',
      endpoint: 'POST /api/v1/land-cover',
      modality: detectedModality,
      reason: 'GeoTIFF classification mask / land-cover statistics request.',
      availability: 'available',
      modelName: 'DFC/SEN12MS Raster Processor',
    };
  }

  if (asksObjects && asksDescribe) {
    return {
      selectedAgent: 'Qwen3-VL + Grounding DINO',
      endpoint: 'POST /api/v1/analyze-and-detect',
      modality: detectedModality,
      reason: 'Combined scene description and object localization requested.',
      availability: 'partial',
      modelName: 'Qwen3-VL + Grounding DINO Tiny',
    };
  }

  if (asksObjects) {
    return {
      selectedAgent: 'Grounding DINO Tiny',
      endpoint: 'POST /api/v1/detect',
      modality: detectedModality,
      reason: 'Object detection / bounding boxes requested.',
      availability: 'available',
      modelName: 'Grounding DINO Tiny (Zero-Shot)',
    };
  }

  return {
    selectedAgent: 'Qwen3-VL-4B-Instruct',
    endpoint: 'POST /api/v1/analyze',
    modality: detectedModality,
    reason: 'Natural-language scene understanding & VQA.',
    availability: 'unverified',
    modelName: 'Qwen3-VL-4B-Instruct',
  };
}

export async function runLiveAnalysis({
  question,
  uploadMode,
  primaryImage,
  baseUrl,
  confidenceThreshold = 0.25,
}) {
  const routing = determineRoutingDecision({ question, uploadMode, primaryImage });

  if (uploadMode === 'change_detection') {
    return {
      isDemo: false,
      status: 'unavailable',
      routing,
      error: 'Change Detection Agent backend endpoint is not yet connected. Enable Demo Mode in Settings to preview the UI.',
    };
  }

  if (!primaryImage?.file) {
    throw new Error('No satellite image is currently loaded.');
  }

  if (routing.endpoint === 'POST /api/v1/land-cover') {
    const form = new FormData();
    form.append('image', primaryImage.file);
    const data = await apiRequest('/api/v1/land-cover', { method: 'POST', body: form, baseUrl });
    return {
      isDemo: false,
      status: 'success',
      routing,
      answer: data.scene_description,
      landCover: data,
      modelInfo: 'DFC/SEN12MS Raster Statistics',
      processingTime: null,
    };
  }

  if (routing.endpoint === 'POST /api/v1/detect') {
    const form = new FormData();
    form.append('image', primaryImage.file);
    form.append('text_prompt', extractDetectionPrompt(question));
    form.append('confidence_threshold', String(confidenceThreshold));
    const data = await apiRequest('/api/v1/detect', { method: 'POST', body: form, baseUrl });
    return {
      isDemo: false,
      status: 'success',
      routing,
      answer: `Detected ${data.detection_count} object(s) for "${extractDetectionPrompt(question)}".`,
      detections: data.detections,
      imageDimensions: { width: data.image_width, height: data.image_height },
      modelInfo: 'Grounding DINO Tiny (Zero-Shot)',
      processingTime: data.processing_time_seconds,
    };
  }

  if (routing.endpoint === 'POST /api/v1/analyze-and-detect') {
    const form = new FormData();
    form.append('image', primaryImage.file);
    form.append('question', question);
    form.append('text_prompt', extractDetectionPrompt(question));
    form.append('confidence_threshold', String(confidenceThreshold));
    const data = await apiRequest('/api/v1/analyze-and-detect', { method: 'POST', body: form, baseUrl });
    return {
      isDemo: false,
      status: data.partial_failure ? 'partial' : data.success ? 'success' : 'error',
      routing,
      answer:
        data.analysis?.answer ||
        (data.detection
          ? `Detected ${data.detection.detection_count} object(s); VQA branch unavailable.`
          : 'Analysis and detection failed.'),
      detections: data.detection?.detections || null,
      imageDimensions: data.detection
        ? { width: data.detection.image_width, height: data.detection.image_height }
        : null,
      modelInfo: data.analysis?.model || 'Grounding DINO Tiny',
      processingTime: data.processing_time_seconds,
      errors: data.errors,
    };
  }

  const form = new FormData();
  form.append('image', primaryImage.file);
  form.append('question', question);
  const data = await apiRequest('/api/v1/analyze', { method: 'POST', body: form, baseUrl });
  return {
    isDemo: false,
    status: 'success',
    routing,
    answer: data.answer,
    modelInfo: data.model,
    processingTime: data.processing_time_seconds,
  };
}

export async function runDemoAnalysis({ question, uploadMode, primaryImage, secondaryImage }) {
  await new Promise((r) => setTimeout(r, 450));

  const routing = determineRoutingDecision({ question, uploadMode, primaryImage });

  if (uploadMode === 'change_detection') {
    return {
      isDemo: true,
      status: 'demo_placeholder',
      routing,
      answer:
        'Demo preview: Change Detection Agent selected for Before/After comparison. Real change masks and area statistics require backend integration.',
      changeDetectionDemo: {
        isDemoPlaceholder: true,
        beforeName: primaryImage?.name || 'Before Image',
        afterName: secondaryImage?.name || 'After Image',
        changeSummary: 'Pending backend Change Detection Agent (no synthetic area generated).',
        categoriesSupported: ['Urban Growth', 'Vegetation Change', 'Water Shift'],
      },
      modelInfo: 'Change Detection Agent (Demo)',
    };
  }

  const dims = primaryImage?.dimensions || { width: 256, height: 256 };

  if (routing.endpoint === 'POST /api/v1/land-cover') {
    return {
      isDemo: true,
      status: 'demo_placeholder',
      routing,
      answer:
        'Demo preview: Land-Cover Raster processor selected. Connect the FastAPI backend with a GeoTIFF mask for verified class percentages.',
      landCover: {
        source_type: 'demo_preview',
        class_percentages: null,
        scene_description: 'Connect FastAPI backend for real pixel percentages.',
      },
      modelInfo: 'Land-Cover Raster (Demo)',
    };
  }

  if (routing.endpoint === 'POST /api/v1/detect' || routing.endpoint === 'POST /api/v1/analyze-and-detect') {
    const promptText = extractDetectionPrompt(question);
    const w = dims.width || 256;
    const h = dims.height || 256;

    return {
      isDemo: true,
      status: 'demo_placeholder',
      routing,
      answer: `Demo preview: Auto-routed to ${routing.selectedAgent} (${routing.endpoint}) for "${promptText}".`,
      detections: [
        {
          label: `${promptText.split(',')[0].trim()}`,
          confidence: 0.0,
          isDemoBox: true,
          box: {
            x_min: Math.round(w * 0.16),
            y_min: Math.round(h * 0.2),
            x_max: Math.round(w * 0.48),
            y_max: Math.round(h * 0.56),
          },
        },
        {
          label: `${(promptText.split(',')[1] || promptText.split(',')[0]).trim()}`,
          confidence: 0.0,
          isDemoBox: true,
          box: {
            x_min: Math.round(w * 0.54),
            y_min: Math.round(h * 0.34),
            x_max: Math.round(w * 0.84),
            y_max: Math.round(h * 0.72),
          },
        },
      ],
      imageDimensions: { width: w, height: h },
      modelInfo: `${routing.modelName} (Demo)`,
      processingTime: null,
    };
  }

  return {
    isDemo: true,
    status: 'demo_placeholder',
    routing,
    answer: `Demo preview: Auto-routed to ${routing.selectedAgent} (${routing.endpoint}). Connect FastAPI with Qwen3-VL weights for live VQA answers.`,
    modelInfo: 'Qwen3-VL-4B-Instruct (Demo)',
    processingTime: null,
  };
}
