import React, { useMemo, useState } from 'react';
import {
  Upload,
  MessageSquare,
  GitBranch,
  Cpu,
  CheckCircle2,
  ArrowRight,
  ScanSearch,
  BarChart3,
  Layers,
  GitCompare,
} from 'lucide-react';
import ModelCard from '../components/ModelCard';
import StatusBadge from '../components/StatusBadge';
import { useAnalysis } from '../context/AnalysisContext';
import { DEMO_MODEL_CATALOG } from '../services/modelService';
import { determineRoutingDecision } from '../services/analysisService';

const SCENARIOS = [
  {
    id: 'optical_vqa',
    label: 'Optical Image',
    uploadMode: 'single',
    name: 'cape_town_s2.png',
    ext: '.png',
    question: 'Describe this satellite image.',
  },
  {
    id: 'sar_detect',
    label: 'SAR Image',
    uploadMode: 'single',
    name: 'sentinel1_sar.tif',
    ext: '.tif',
    question: 'Detect ships in this SAR image.',
  },
  {
    id: 'mask_lc',
    label: 'Land-Cover Mask',
    uploadMode: 'single',
    name: 'dfc_mask.tif',
    ext: '.tif',
    question: 'Describe the land-cover percentages.',
  },
  {
    id: 'change',
    label: 'Before + After',
    uploadMode: 'change_detection',
    name: 'before.png',
    ext: '.png',
    question: 'Identify newly constructed buildings.',
  },
];

const MODEL_ICONS = {
  qwen_vl: Cpu,
  grounding_dino: ScanSearch,
  land_cover: BarChart3,
  sar_optical: Layers,
};

export default function AgenticRouter() {
  const { latestRoutingTrace } = useAnalysis();
  const [scenario, setScenario] = useState(SCENARIOS[0]);
  const [question, setQuestion] = useState(SCENARIOS[0].question);

  const routing = useMemo(() => {
    return determineRoutingDecision({
      question,
      uploadMode: scenario.uploadMode,
      primaryImage: { name: scenario.name, ext: scenario.ext },
    });
  }, [question, scenario]);

  const active = latestRoutingTrace || {
    ...routing,
    question,
    stage: 'Demo Preview',
    status: routing.availability,
  };

  const steps = [
    { icon: Upload, title: 'Upload Image', detail: active.modality },
    { icon: MessageSquare, title: 'Ask Question', detail: active.question || question },
    { icon: GitBranch, title: 'Auto-Route', detail: 'Inspects image + query' },
    { icon: Cpu, title: 'Select Model', detail: active.selectedAgent },
    { icon: CheckCircle2, title: 'Result', detail: active.endpoint },
  ];

  const coreModels = DEMO_MODEL_CATALOG.filter((m) => m.id !== 'change_detection');
  const changeAgent = DEMO_MODEL_CATALOG.find((m) => m.id === 'change_detection');

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-semibold text-[#1E1D1B]">Agentic Router</h2>
          <p className="mt-1 text-xs text-[#6E685F]">
            Automatically routes 1 uploaded image (or Before/After pair) to the matching model.
          </p>
        </div>
        <StatusBadge status="demo" label="Demo Routing Preview" />
      </div>

      {/* Visual Flow */}
      <section className="sat-card p-5 space-y-5">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-5">
          {steps.map((s, idx) => {
            const Icon = s.icon;
            return (
              <div key={s.title} className="flex items-center gap-2">
                <div className="flex-1 rounded-xl border border-[#E4DDD0] bg-[#FAF8F4] p-3 h-full">
                  <div className="flex items-center gap-2 text-[#2F5D50]">
                    <Icon className="h-4 w-4 shrink-0" />
                    <span className="text-xs font-semibold text-[#1E1D1B]">{s.title}</span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-[11px] text-[#6E685F]">{s.detail}</p>
                </div>
                {idx < steps.length - 1 && (
                  <ArrowRight className="hidden h-4 w-4 shrink-0 text-[#B8AD9B] md:block" />
                )}
              </div>
            );
          })}
        </div>

        {/* Simple Interactive Tester */}
        <div className="grid grid-cols-1 gap-4 border-t border-[#EFEAE0] pt-4 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-6">
            <div className="flex flex-wrap gap-2">
              {SCENARIOS.map((sc) => (
                <button
                  key={sc.id}
                  type="button"
                  onClick={() => {
                    setScenario(sc);
                    setQuestion(sc.question);
                  }}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                    scenario.id === sc.id
                      ? 'border-[#2F5D50] bg-[#E3EFE9] text-[#1F4E3D]'
                      : 'border-[#DCD3C4] bg-[#FAF8F4] text-[#4A463F] hover:bg-white'
                  }`}
                >
                  {sc.label}
                </button>
              ))}
            </div>
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              aria-label="Test routing question"
              className="w-full rounded-lg border border-[#DCD3C4] bg-[#FAF8F4] px-3 py-2 text-xs text-[#1E1D1B] focus:border-[#2F5D50] focus:bg-white focus:outline-none"
            />
          </div>

          <div className="rounded-xl border border-[#E4DDD0] bg-[#FAF8F4] p-4 space-y-2 text-xs lg:col-span-6">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[#1E1D1B]">Selected: {routing.selectedAgent}</span>
              <StatusBadge status={routing.availability} label={routing.endpoint} />
            </div>
            <p className="text-[#6E685F]">{routing.reason}</p>
          </div>
        </div>
      </section>

      {/* Core Models */}
      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-[#1E1D1B]">Core Models</h3>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {coreModels.map((model) => (
            <ModelCard
              key={model.id}
              name={model.name}
              role={model.role}
              status={model.demoStatus}
              statusLabel={model.demoStatusLabel}
              endpoint={model.endpoint}
              purposes={model.purposes}
              icon={MODEL_ICONS[model.id]}
              highlighted={routing.selectedAgent.includes(model.name.split(' ')[0])}
            />
          ))}
        </div>
      </section>

      {/* Independent Change Detection Agent */}
      {changeAgent && (
        <section className="space-y-3">
          <h3 className="text-sm font-semibold text-[#1E1D1B]">
            Independent Agent — Change Detection
          </h3>
          <ModelCard
            name={changeAgent.name}
            role={changeAgent.role}
            status={changeAgent.demoStatus}
            statusLabel={changeAgent.demoStatusLabel}
            endpoint={changeAgent.endpoint}
            purposes={changeAgent.purposes}
            icon={GitCompare}
            highlighted={routing.selectedAgent === 'Change Detection Agent'}
          />
        </section>
      )}
    </div>
  );
}
