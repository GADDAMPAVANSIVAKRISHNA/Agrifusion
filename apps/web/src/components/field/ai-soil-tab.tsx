"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
    ApiError,
    aiSoilApi,
    soilApi,
    type AiSoilModelCatalogItem,
    type AiSoilModelCatalogResponse,
    type AiSoilPredictionJobOut,
    type AiSoilPredictionOut,
    type Field,
    type ShcFieldContextResponse,
    type SoilFieldSummary,
    type WosisNearbyResponse,
} from "@/lib/api";
import { useOrg } from "@/components/org-context";
import { getModelPerformanceUrl, cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { toast } from "sonner";
import {
    AlertTriangle,
    BarChart3,
    CheckCircle2,
    ChevronDown,
    ChevronUp,
    Clock,
    Database,
    ExternalLink,
    FlaskConical,
    HelpCircle,
    Info,
    Loader2,
    Play,
    RefreshCw,
    ShieldAlert,
    ShieldCheck,
    XCircle,
} from "lucide-react";

const DEFAULT_MODEL_ID = "S4_opt_xgboost_ph_clean";
const MAX_POLL_ATTEMPTS = 60;
const POLL_INTERVAL_MS = 1500;

const TERMINAL_JOB_STATUSES = new Set([
    "succeeded",
    "completed_withheld",
    "failed",
    "cancelled",
    "timed_out",
]);

interface TierStyle {
    label: string;
    badgeClass: string;
    explanation: string;
    showsNumeric: boolean;
}

const TIER_STYLES: Record<string, TierStyle> = {
    EXPERIMENTAL_ELIGIBLE: {
        label: "Experimental Eligible",
        badgeClass: "bg-success-subtle text-success border-success/30",
        explanation:
            "Input requirements and baseline checks passed for offline experimental review. Not a laboratory measurement or calibrated confidence.",
        showsNumeric: true,
    },
    EXPERIMENTAL_CAUTION: {
        label: "Experimental Caution",
        badgeClass: "bg-warning-subtle text-warning border-warning/30",
        explanation:
            "One or more provisional warning flags (e.g., OOD, sparse sequence, or spatial clearance limit) were triggered. Treat this estimate with caution.",
        showsNumeric: true,
    },
    EXPERIMENTAL_LOW_RELIABILITY: {
        label: "Low Reliability",
        badgeClass: "bg-danger-subtle text-danger border-danger/30",
        explanation:
            "Multiple severe warnings were detected (such as strong distribution shift, unsuitable field clearance, or temporal issues).",
        showsNumeric: true,
    },
    WITHHELD_UNRELIABLE: {
        label: "Withheld (Unreliable)",
        badgeClass: "bg-danger-subtle text-danger border-danger/40",
        explanation:
            "Numeric prediction suppressed by backend safety policy due to missing required inputs, excessive missingness, invalid data, or physically implausible output.",
        showsNumeric: false,
    },
    RESEARCH_ONLY_SUPPRESSED: {
        label: "Research-Only (Suppressed)",
        badgeClass: "bg-muted text-muted-foreground border-border",
        explanation:
            "Tier-3 research comparison model (e.g., Ridge or RF OC baseline). Numeric predictions are intentionally hidden by safety policy.",
        showsNumeric: false,
    },
};

const MODEL_LABELS: Record<string, string> = {
    S4_opt_xgboost_ph_clean: "XGBoost Optimized (pH · 126 features · Tier 1)",
    S6_D01_ph_clean: "Static MLP D01 (pH · 44 features · Tier 1)",
    S6_D01_oc_pct_clean: "Static MLP D01 (% OC · 44 features · Tier 1)",
    S6_D05_moddrop15_ph_clean: "Temporal CNN D05 mod-drop (pH · seq · Tier 2)",
    S7_M03: "Multitask Temporal CNN M03 (pH + % OC · Tier 2)",
    S7_M05: "Multitask Attention M05 (pH + % OC · Tier 2)",
    S5_A10_random_forest_oc_pct_clean: "Random Forest A10 (% OC · Research-Only)",
    S1_ridge_oc_pct_clean: "Ridge Linear (% OC · Research-Only)",
};

const FLAG_DESCRIPTIONS: Record<string, string> = {
    OUT_OF_DISTRIBUTION_UNIVARIATE: "At least one predictor is >5 standard deviations from the training distribution.",
    OUT_OF_DISTRIBUTION_MULTIVARIATE: "Combined feature profile exceeds the 99th-percentile training Mahalanobis distance.",
    OUT_OF_DISTRIBUTION_PCA_RECON: "Feature correlation pattern deviates from the training PCA subspace (>99th percentile).",
    OUTSIDE_TRAIN_ENVELOPE: "One or more predictors fall outside the min/max range seen during training.",
    UNSEEN_CATEGORY: "Terrain landform category was not present during model training.",
    GEOGRAPHIC_EXTRAPOLATION: "Location falls outside the India advisory bounding box.",
    PARTIAL_MISSING_SATELLITE_MODALITY: "One or more satellite modalities (S1/S2/Landsat) were unavailable.",
    SPARSE_TEMPORAL_SEQUENCE: "Very few historical satellite observations were available in the lookback window.",
    STALE_SATELLITE_OBSERVATION: "Latest available satellite scene is older than the recommended recency threshold.",
    LANDSAT_THERMAL_UNUSABLE: "Landsat thermal band observations did not pass quality screening.",
    UNSUITABLE_SPATIAL_SUPPORT: "Sampling point sits too close to a field boundary or hole (<10 m clearance).",
    PARTIAL_NATIVE_PIXEL_SUPPORT: "Field area covers fewer than 1.5 native 100 m Landsat thermal pixels.",
    OC_VARIANCE_COMPRESSION_CAVEAT: "High organic carbon (>0.75% OC) tends to be underpredicted and low OC (<0.40%) overpredicted.",
    RESEARCH_ONLY_MODEL: "Model is restricted to academic comparison; numeric output is suppressed.",
    EXCESSIVE_MISSINGNESS: "50% or more of required model predictors were missing.",
    MISSING_REQUIRED_MODALITY: "A required weather or terrain anchor modality was unavailable.",
    PHYSICALLY_IMPLAUSIBLE_OUTPUT: "Model output fell outside valid physical bounds and was withheld.",
    OPERATIONAL_DATE_UNVERIFIED: "Archive publication timestamp was not verified for operational date alignment.",
};

function makeIdempotencyKey(fieldId: string, modelId: string): string {
    const shortField = fieldId.replace(/-/g, "").slice(0, 8);
    const shortModel = modelId.replace(/[^A-Za-z0-9]/g, "").slice(0, 12);
    const ts = Date.now().toString(36);
    const rand = Math.random().toString(36).slice(2, 7);
    return `ui_${shortField}_${shortModel}_${ts}_${rand}`;
}

function formatDate(iso: string | null | undefined, withSeconds = false): string {
    if (!iso) return "-";
    try {
        return new Date(iso).toLocaleString(undefined, {
            year: "numeric",
            month: "short",
            day: "numeric",
            hour: "2-digit",
            minute: "2-digit",
            ...(withSeconds ? { second: "2-digit" } : {}),
        });
    } catch {
        return iso;
    }
}

function getSourceMode(
    prediction: AiSoilPredictionOut | null | undefined,
    linkedJob?: AiSoilPredictionJobOut | null,
): string {
    const raw = prediction?.data_provenance_json?.source_mode;
    if (typeof raw === "string" && raw.trim()) return raw;
    if (linkedJob?.input_mode) return linkedJob.input_mode;
    return "unknown";
}

function formatSourceBadge(sourceMode: string): { label: string; shortLabel: string; isDemo: boolean; className: string } {
    if (sourceMode === "dev_fixture") {
        return {
            label: "Offline Demo (dev_fixture)",
            shortLabel: "Offline Demo",
            isDemo: true,
            className: "border-warning/40 bg-warning-subtle text-warning",
        };
    }
    if (sourceMode === "cached_feature_snapshot") {
        return {
            label: "Cached Snapshot (offline)",
            shortLabel: "Cached Snapshot",
            isDemo: false,
            className: "border-border bg-muted text-muted-foreground",
        };
    }
    return {
        label: sourceMode === "unknown" ? "Experimental" : sourceMode,
        shortLabel: sourceMode === "unknown" ? "Experimental" : sourceMode,
        isDemo: false,
        className: "border-border bg-muted text-muted-foreground",
    };
}

function formatOutputUnit(rawUnit: string | null | undefined, target: string): string {
    if (target === "ph_clean") {
        return "pH units (SHC assay ratio unspecified)";
    }
    if (target === "oc_pct_clean") {
        return "% OC (NOT carbon stock t/ha)";
    }
    return rawUnit || "-";
}

function formatError(err: unknown): string {
    if (err instanceof ApiError) {
        if (err.status === 401) return "Your session expired. Please sign in again.";
        if (err.status === 403) return err.detail || "You do not have permission for this action.";
        if (err.status === 404) return "Field or prediction record not found in this workspace.";
        if (err.status === 409) return "A duplicate request key conflicted with another field. Please try again.";
        if (err.status === 429) return "Too many prediction requests. Please wait a minute and retry.";
        return err.detail || `Request failed (${err.status}).`;
    }
    if (err instanceof Error) return err.message;
    return "Unexpected error communicating with the API.";
}

interface AiSoilTabProps {
    field: Field;
    activeTab?: string;
}

export default function AiSoilTab({ field, activeTab }: AiSoilTabProps) {
    const { currentOrg, user } = useOrg();
    const currentRole = user?.orgs.find((o) => o.id === currentOrg?.id)?.role;
    const isViewer = currentRole === "viewer";

    const [catalog, setCatalog] = useState<AiSoilModelCatalogResponse | null>(null);
    const [jobs, setJobs] = useState<AiSoilPredictionJobOut[]>([]);
    const [predictions, setPredictions] = useState<AiSoilPredictionOut[]>([]);
    const [loading, setLoading] = useState(true);
    const [loadError, setLoadError] = useState<string | null>(null);

    // Separate soil reference contexts (strictly never mixed with AI estimates!)
    const [soilGrids, setSoilGrids] = useState<SoilFieldSummary | null>(null);
    const [shcContext, setShcContext] = useState<ShcFieldContextResponse | null>(null);
    const [wosisNearby, setWosisNearby] = useState<WosisNearbyResponse | null>(null);

    // Controls
    const [selectedModelId, setSelectedModelId] = useState<string>(DEFAULT_MODEL_ID);
    const [samplingMode, setSamplingMode] = useState<"max_interior" | "centroid">("max_interior");
    const [referenceDate, setReferenceDate] = useState<string>("");
    const [submitting, setSubmitting] = useState(false);
    const [cancelling, setCancelling] = useState(false);
    const [activeJob, setActiveJob] = useState<AiSoilPredictionJobOut | null>(null);
    const [pollTimedOut, setPollTimedOut] = useState(false);

    // History filters & details drawer
    const [filterModel, setFilterModel] = useState<string>("all");
    const [filterDate, setFilterDate] = useState<string>("");
    const [expandedPredId, setExpandedPredId] = useState<string | null>(null);
    const [modelPerfUrl, setModelPerfUrl] = useState(() => getModelPerformanceUrl());

    const submitLockRef = useRef(false);
    const pollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
    const pollCountRef = useRef(0);
    const mountedRef = useRef(true);

    useEffect(() => {
        setModelPerfUrl(getModelPerformanceUrl(window.location.hostname));
    }, []);

    const stopPolling = useCallback(() => {
        if (pollTimerRef.current) {
            clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
        }
        pollCountRef.current = 0;
    }, []);

    useEffect(() => {
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
            stopPolling();
        };
    }, [stopPolling]);

    // Clean up polling whenever user switches fields, orgs, or away from this tab
    useEffect(() => {
        if (activeTab && activeTab !== "ai-soil") {
            stopPolling();
        }
    }, [activeTab, stopPolling]);

    const loadAll = useCallback(async (signal?: AbortSignal) => {
        setLoading(true);
        setLoadError(null);
        try {
            const [catRes, listRes] = await Promise.all([
                aiSoilApi.models(signal),
                aiSoilApi.list(field.id, 50, signal),
            ]);
            if (!mountedRef.current || signal?.aborted) return;
            setCatalog(catRes);
            setJobs(listRes.jobs);
            setPredictions(listRes.predictions);

            const hasDefault = catRes.models.some((m) => m.model_id === DEFAULT_MODEL_ID);
            if (!hasDefault && catRes.models.length > 0) {
                setSelectedModelId(catRes.models[0].model_id);
            }

            // Load reference soil sources independently (best-effort, non-blocking)
            Promise.allSettled([
                soilApi.getSummary(field.id),
                soilApi.getShcContext(field.id, 25),
                aiSoilApi.getWosisNearby(field.id, 300, 5, signal),
            ]).then(([sg, shc, wosis]) => {
                if (!mountedRef.current || signal?.aborted) return;
                setSoilGrids(sg.status === "fulfilled" ? sg.value : null);
                setShcContext(shc.status === "fulfilled" ? shc.value : null);
                setWosisNearby(wosis.status === "fulfilled" ? wosis.value : null);
            });
        } catch (err) {
            if (signal?.aborted || !mountedRef.current) return;
            setLoadError(formatError(err));
        } finally {
            if (mountedRef.current && !signal?.aborted) {
                setLoading(false);
            }
        }
    }, [field.id]);

    useEffect(() => {
        stopPolling();
        const ctrl = new AbortController();
        setActiveJob(null);
        setPollTimedOut(false);
        loadAll(ctrl.signal);
        return () => {
            ctrl.abort();
            stopPolling();
        };
    }, [field.id, currentOrg?.id, loadAll, stopPolling]);

    const startPolling = useCallback((jobId: string) => {
        stopPolling();
        setPollTimedOut(false);
        pollCountRef.current = 0;
        pollTimerRef.current = setInterval(async () => {
            if (!mountedRef.current) {
                stopPolling();
                return;
            }
            pollCountRef.current += 1;
            if (pollCountRef.current > MAX_POLL_ATTEMPTS) {
                stopPolling();
                setPollTimedOut(true);
                toast.warning("Polling paused after 90 seconds. Click Refresh to check job status.");
                return;
            }
            try {
                const updated = await aiSoilApi.getJob(field.id, jobId);
                if (!mountedRef.current) return;
                setActiveJob(updated);
                if (TERMINAL_JOB_STATUSES.has(updated.status)) {
                    stopPolling();
                    if (updated.status === "succeeded") {
                        toast.success("Experimental AI prediction completed.");
                    } else if (updated.status === "completed_withheld") {
                        toast.info("Job completed; numeric output withheld by reliability policy.");
                    } else if (updated.status === "cancelled") {
                        toast.info("Prediction job cancelled.");
                    } else {
                        toast.error(updated.error_message || `Job ended with status: ${updated.status}`);
                    }
                    loadAll();
                }
            } catch (err) {
                if (err instanceof ApiError && (err.status === 401 || err.status === 403 || err.status === 404)) {
                    stopPolling();
                    toast.error(formatError(err));
                }
            }
        }, POLL_INTERVAL_MS);
    }, [field.id, loadAll, stopPolling]);

    const handleSubmit = async () => {
        if (submitLockRef.current || isViewer) return;
        submitLockRef.current = true;
        setSubmitting(true);
        setPollTimedOut(false);
        try {
            const payload = {
                model_id: selectedModelId,
                idempotency_key: makeIdempotencyKey(field.id, selectedModelId),
                input_mode: "dev_fixture" as const,
                fixture_index: 0,
                sampling_mode: samplingMode,
                ...(referenceDate ? { reference_date: referenceDate } : {}),
                timeout_s: 60,
            };
            const job = await aiSoilApi.submit(field.id, payload);
            setActiveJob(job);
            if (job.worker_online_at_enqueue === false) {
                toast.warning("Job queued, but AI inference worker appears offline. Start the optional worker to process it.");
            } else {
                toast.success("AI soil prediction job queued.");
            }
            if (!TERMINAL_JOB_STATUSES.has(job.status)) {
                startPolling(job.id);
            } else {
                loadAll();
            }
        } catch (err) {
            toast.error(formatError(err));
        } finally {
            setSubmitting(false);
            submitLockRef.current = false;
        }
    };

    const handleCancel = async () => {
        if (!activeJob || cancelling || isViewer) return;
        setCancelling(true);
        try {
            const cancelled = await aiSoilApi.cancelJob(field.id, activeJob.id);
            setActiveJob(cancelled);
            if (TERMINAL_JOB_STATUSES.has(cancelled.status)) {
                stopPolling();
            }
            toast.info("Cancellation requested.");
            loadAll();
        } catch (err) {
            toast.error(formatError(err));
        } finally {
            setCancelling(false);
        }
    };

    const selectedModelMeta: AiSoilModelCatalogItem | undefined = catalog?.models.find(
        (m) => m.model_id === selectedModelId,
    );

    // Latest prediction per target (strictly newest record — may come from different models/jobs!)
    const latestPh = useMemo(
        () => predictions.find((p) => p.target_variable === "ph_clean") ?? null,
        [predictions],
    );
    const latestOc = useMemo(
        () => predictions.find((p) => p.target_variable === "oc_pct_clean") ?? null,
        [predictions],
    );
    const latestAny = predictions[0] ?? null;
    const latestPhJob = useMemo(
        () => (latestPh ? jobs.find((j) => j.id === latestPh.job_id) ?? null : null),
        [jobs, latestPh],
    );
    const latestOcJob = useMemo(
        () => (latestOc ? jobs.find((j) => j.id === latestOc.job_id) ?? null : null),
        [jobs, latestOc],
    );
    const latestAnyJob = useMemo(
        () => (latestAny ? jobs.find((j) => j.id === latestAny.job_id) ?? null : null),
        [jobs, latestAny],
    );
    const mixedResultJobs = Boolean(latestPh && latestOc && latestPh.job_id !== latestOc.job_id);
    const latestAnyModelMeta = useMemo(
        () => (latestAny ? catalog?.models.find((m) => m.model_id === latestAny.model_id) : undefined),
        [catalog, latestAny],
    );

    const lastSucceededJob = useMemo(
        () => jobs.find((j) => j.status === "succeeded" || j.status === "completed_withheld") ?? null,
        [jobs],
    );

    const filteredPredictions = useMemo(() => {
        return predictions.filter((p) => {
            if (filterModel !== "all" && p.model_id !== filterModel) return false;
            if (filterDate && !String(p.created_at).startsWith(filterDate) && p.reference_date !== filterDate) return false;
            return true;
        });
    }, [predictions, filterModel, filterDate]);

    // Count repeated identical runs (including dev_fixture runs with same model/checksum/value even if ref_date differs)
    // vs dual-head multitask pairs for transparent history labels
    const historyAnnotations = useMemo(() => {
        const bySig = new Map<string, number>();
        const byExactSig = new Map<string, number>();
        const byJob = new Map<string, number>();
        for (const p of predictions) {
            const job = jobs.find((j) => j.id === p.job_id) ?? null;
            const mode = getSourceMode(p, job);
            const sig = `${p.model_id}|${p.target_variable}|${mode}|${p.model_checksum_sha256_prefix16}|${p.predicted_value ?? "suppressed"}`;
            const exactSig = `${sig}|${p.reference_date ?? ""}`;
            bySig.set(sig, (bySig.get(sig) ?? 0) + 1);
            byExactSig.set(exactSig, (byExactSig.get(exactSig) ?? 0) + 1);
            byJob.set(p.job_id, (byJob.get(p.job_id) ?? 0) + 1);
        }
        return { bySig, byExactSig, byJob };
    }, [predictions, jobs]);

    // Check whether genuine comparable history (>=2 display-eligible predictions for same model & target) exists
    const comparableSeriesCount = useMemo(() => {
        const counts = new Map<string, number>();
        for (const p of predictions) {
            if (!p.display_eligible || p.predicted_value == null) continue;
            const k = `${p.model_id}__${p.target_variable}`;
            counts.set(k, (counts.get(k) ?? 0) + 1);
        }
        return Math.max(0, ...Array.from(counts.values()));
    }, [predictions]);

    const modalityItems = useMemo(() => {
        const refPred = latestAny;
        const activeMeta = refPred ? latestAnyModelMeta : selectedModelMeta;
        const cov = refPred?.feature_availability_json?.modality_coverage ?? {};
        const missing = new Set(refPred?.feature_availability_json?.missing_modalities ?? []);
        const seqSensors = refPred?.temporal_usability_json?.sensors ?? {};
        const isSeqModel = Boolean(refPred?.temporal_usability_json?.sequence_model) || (activeMeta?.sequences?.length ?? 0) > 0;
        const modelUses126 = activeMeta?.raw_features === 126;
        const modelSeqs = new Set(activeMeta?.sequences ?? []);
        const defs = [
            { key: "sentinel1", seqKey: "s1", label: "Sentinel-1 SAR", required: modelUses126 || modelSeqs.has("s1") },
            { key: "sentinel2", seqKey: "s2", label: "Sentinel-2 Optical", required: modelUses126 || modelSeqs.has("s2") },
            { key: "landsat", seqKey: "ls", label: "Landsat 8/9 C2 L2", required: modelUses126 || modelSeqs.has("ls") },
            { key: "weather", seqKey: null, label: "Historical Weather (ERA5-Land)", required: true },
            { key: "terrain", seqKey: null, label: "Terrain (DEM + MERIT Hydro)", required: true },
        ];
        type ModStatus = "available" | "missing" | "not_required" | "awaiting" | "unavailable";
        return defs.map((d): { key: string; label: string; required: boolean; status: ModStatus; pct: number | null; detail?: string } => {
            if (!refPred) {
                return { ...d, status: d.required ? "awaiting" : "not_required", pct: null };
            }
            if (!d.required && !(d.key in cov) && !(d.seqKey && d.seqKey in seqSensors)) {
                return { ...d, status: "not_required", pct: null };
            }
            if (missing.has(d.key)) {
                return { ...d, status: "missing", pct: 0 };
            }
            if (d.key in cov) {
                return { ...d, status: "available", pct: Math.round(cov[d.key] * 100) };
            }
            if (d.seqKey && isSeqModel && d.seqKey in seqSensors) {
                const nObs = Number(seqSensors[d.seqKey]?.post_cap_obs_count ?? 0);
                if (nObs > 0) {
                    return { ...d, status: "available", pct: null, detail: `${nObs} obs` };
                }
                return { ...d, status: "missing", pct: 0 };
            }
            return { ...d, status: "unavailable", pct: null };
        });
    }, [latestAny, latestAnyModelMeta, selectedModelMeta]);

    const activeJobRunning = activeJob != null && !TERMINAL_JOB_STATUSES.has(activeJob.status);

    if (loading) {
        return (
            <div className="space-y-3" aria-busy="true" aria-label="Loading AI soil predictions">
                <Skeleton className="h-16 w-full rounded-lg" />
                <Skeleton className="h-44 w-full rounded-lg" />
                <Skeleton className="h-32 w-full rounded-lg" />
            </div>
        );
    }

    if (loadError) {
        return (
            <div className="rounded-lg border border-danger/30 bg-danger-subtle p-4 space-y-2">
                <div className="flex items-center gap-2 text-sm font-semibold text-danger">
                    <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
                    Unable to load AI Soil Prediction data
                </div>
                <p className="text-xs text-muted-foreground">{loadError}</p>
                <Button size="sm" variant="outline" onClick={() => loadAll()} className="h-8 text-xs">
                    <RefreshCw className="h-3.5 w-3.5 mr-1.5" /> Retry
                </Button>
            </div>
        );
    }

    return (
        <div className="space-y-4 pb-4">
            {/* Mandatory Scientific Transparency Banner */}
            <div className="rounded-lg border border-warning/40 bg-warning-subtle p-3 space-y-1.5">
                <div className="flex items-start gap-2">
                    <FlaskConical className="h-4 w-4 shrink-0 text-warning mt-0.5" aria-hidden="true" />
                    <div className="space-y-1 min-w-0">
                        <p className="text-xs font-semibold text-foreground leading-snug">
                            Experimental AI estimate — not a substitute for laboratory soil testing.
                        </p>
                        <p className="text-[11px] text-muted-foreground leading-relaxed">
                            Gate 10 (calibrated prediction intervals) and Gate 15 (independent field-level lab validation) remain{" "}
                            <span className="font-mono font-medium text-foreground">BLOCKED</span>. Do not apply fertilizer or lime based solely on experimental estimates.
                        </p>
                        <a
                            href={modelPerfUrl}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 text-[11px] font-medium text-primary hover:underline focus:outline-none focus:ring-2 focus:ring-primary rounded"
                        >
                            <BarChart3 className="h-3 w-3" aria-hidden="true" />
                            View Model Performance (MAE, RMSE, R²)
                            <ExternalLink className="h-2.5 w-2.5" aria-hidden="true" />
                        </a>
                    </div>
                </div>
            </div>

            {/* Section 1: Prediction Controls */}
            <section className="rounded-lg border bg-card p-3 space-y-3" aria-labelledby="ai-controls-heading">
                <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                        <h3 id="ai-controls-heading" className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                            Prediction Controls
                        </h3>
                        <p className="text-sm font-semibold truncate mt-0.5">{field.name}</p>
                        <p className="text-[11px] text-muted-foreground">
                            {field.area_ha != null ? `${field.area_ha.toFixed(2)} ha` : "Area unavailable"}
                            {" · "}Input: <span className="font-mono">Offline dev fixture</span>
                        </p>
                    </div>
                    <span
                        className={cn(
                            "shrink-0 inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium",
                            catalog?.worker_online
                                ? "bg-success-subtle text-success border-success/30"
                                : "bg-warning-subtle text-warning border-warning/30",
                        )}
                    >
                        <span
                            className={cn(
                                "h-1.5 w-1.5 rounded-full",
                                catalog?.worker_online ? "bg-success" : "bg-warning",
                            )}
                            aria-hidden="true"
                        />
                        {catalog?.worker_online ? "Worker online" : "Worker offline"}
                    </span>
                </div>

                {!catalog?.worker_online && (
                    <div className="rounded border border-warning/30 bg-warning-subtle/60 px-2.5 py-2 text-[11px] text-muted-foreground">
                        The optional isolated <code className="font-mono">ai-soil-inference</code> worker is currently offline. Jobs can still be viewed; queued jobs wait until the worker starts. Existing OpenFarm features continue normally.
                    </div>
                )}

                <div className="space-y-2.5">
                    <div className="space-y-1">
                        <Label htmlFor="ai-model-select" className="text-[11px] font-medium">
                            Frozen model bundle
                        </Label>
                        <select
                            id="ai-model-select"
                            value={selectedModelId}
                            onChange={(e) => setSelectedModelId(e.target.value)}
                            disabled={submitting || activeJobRunning}
                            className="h-9 w-full rounded-md border border-input bg-background px-2.5 text-xs focus:outline-none focus:ring-2 focus:ring-ring"
                        >
                            {(catalog?.models ?? []).map((m) => (
                                <option key={m.model_id} value={m.model_id}>
                                    {MODEL_LABELS[m.model_id] ?? m.model_id}
                                </option>
                            ))}
                        </select>
                        {selectedModelMeta?.research_only && (
                            <p className="text-[11px] text-muted-foreground flex items-center gap-1">
                                <Info className="h-3 w-3 shrink-0" aria-hidden="true" />
                                Research-only model: backend runs checks, but numeric values stay suppressed.
                            </p>
                        )}
                    </div>

                    <div className="grid grid-cols-1 gap-2">
                        <div className="space-y-1">
                            <Label htmlFor="ai-ref-date" className="text-[11px] font-medium">
                                Reference date (optional)
                            </Label>
                            <Input
                                id="ai-ref-date"
                                type="date"
                                value={referenceDate}
                                onChange={(e) => setReferenceDate(e.target.value)}
                                disabled={submitting || activeJobRunning}
                                className="h-8 text-xs"
                            />
                        </div>
                        <div className="space-y-1">
                            <Label htmlFor="ai-sampling-mode" className="text-[11px] font-medium">
                                Spatial anchor
                            </Label>
                            <select
                                id="ai-sampling-mode"
                                value={samplingMode}
                                onChange={(e) => setSamplingMode(e.target.value as "max_interior" | "centroid")}
                                disabled={submitting || activeJobRunning}
                                className="h-8 w-full rounded-md border border-input bg-background px-2 text-xs focus:outline-none focus:ring-2 focus:ring-ring"
                            >
                                <option value="max_interior">Max-interior (recommended)</option>
                                <option value="centroid">Polygon centroid</option>
                            </select>
                        </div>
                    </div>
                </div>

                {isViewer && (
                    <p className="text-[11px] text-muted-foreground">
                        Viewer role is read-only. Ask an owner, admin, or member to run predictions.
                    </p>
                )}

                <div className="flex flex-wrap gap-2">
                    <Button
                        size="sm"
                        className="flex-1 h-8 text-xs"
                        onClick={handleSubmit}
                        disabled={submitting || activeJobRunning || isViewer}
                    >
                        {submitting || activeJobRunning ? (
                            <Loader2 className="h-3.5 w-3.5 mr-1.5 animate-spin" />
                        ) : (
                            <Play className="h-3.5 w-3.5 mr-1.5" />
                        )}
                        {activeJobRunning ? `Processing (${activeJob.status})` : "Run Offline Demo Prediction"}
                    </Button>
                    {activeJobRunning && !isViewer && (
                        <Button
                            size="sm"
                            variant="outline"
                            className="h-8 text-xs"
                            onClick={handleCancel}
                            disabled={cancelling}
                        >
                            {cancelling ? <Loader2 className="h-3.5 w-3.5 animate-spin mr-1" /> : <XCircle className="h-3.5 w-3.5 mr-1" />}
                            Cancel
                        </Button>
                    )}
                    <Button
                        size="sm"
                        variant="ghost"
                        className="h-8 px-2"
                        onClick={() => loadAll()}
                        title="Refresh prediction history"
                        aria-label="Refresh prediction history"
                    >
                        <RefreshCw className="h-3.5 w-3.5" />
                    </Button>
                </div>

                <div className="flex items-center justify-between text-[11px] text-muted-foreground border-t pt-2 gap-2">
                    <span className="flex items-center gap-1 truncate">
                        <Clock className="h-3 w-3 shrink-0" aria-hidden="true" />
                        Last completed: {formatDate(lastSucceededJob?.completed_at, true)}
                    </span>
                    {pollTimedOut && <span className="text-warning font-medium shrink-0">Poll paused</span>}
                </div>
            </section>

            {/* Section 2: Soil Prediction Results */}
            <section className="rounded-lg border bg-card p-3 space-y-2.5" aria-labelledby="ai-results-heading">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <h3 id="ai-results-heading" className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                        Soil Prediction Results
                    </h3>
                    <span className="rounded border border-warning/40 bg-warning-subtle px-1.5 py-0.5 font-mono text-[10px] text-warning whitespace-nowrap shrink-0">
                        Offline Demo · Not Live Field
                    </span>
                </div>

                <div className="grid grid-cols-1 gap-2">
                    <PredictionResultCard
                        title="Estimated Soil pH"
                        unit="pH units (SHC assay ratio unspecified)"
                        prediction={latestPh}
                        linkedJob={latestPhJob}
                        decimals={2}
                    />
                    <PredictionResultCard
                        title="Estimated Organic Carbon"
                        unit="% OC (NOT carbon stock t/ha)"
                        prediction={latestOc}
                        linkedJob={latestOcJob}
                        decimals={3}
                    />
                </div>

                {mixedResultJobs && (
                    <p className="rounded border border-border bg-muted/40 px-2 py-1.5 text-[10px] text-muted-foreground leading-relaxed">
                        The pH and Organic Carbon cards above come from <strong className="text-foreground">different runs / models</strong>. Check each card&apos;s own model ID and reference date.
                    </p>
                )}

                {latestAny ? (
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] border-t pt-2 text-muted-foreground">
                        <span>
                            Calibrated interval: <strong className="text-foreground font-medium">Unavailable (Gate 10 BLOCKED)</strong>
                        </span>
                        <span className="text-[10px]">
                            Each card shows its own model, ref date &amp; source mode.
                        </span>
                    </div>
                ) : (
                    <p className="text-[11px] text-muted-foreground">
                        No offline demo AI prediction has been generated for this field yet. Select a model above and click Run Offline Demo Prediction.
                    </p>
                )}
            </section>

            {/* Section 3: Data Availability */}
            <section className="rounded-lg border bg-card p-3 space-y-2" aria-labelledby="ai-avail-heading">
                <div className="space-y-0.5">
                    <h3 id="ai-avail-heading" className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                        Data Availability (5 Modalities)
                    </h3>
                    <p className="text-[10px] text-muted-foreground font-mono truncate">
                        {latestAny
                            ? `Scoped to latest run: ${latestAny.model_id} (${latestAny.target_variable})`
                            : `Awaiting run for selected model: ${selectedModelId}`}
                    </p>
                </div>
                <ul className="space-y-1.5">
                    {modalityItems.map((item) => (
                        <li key={item.key} className="flex items-center justify-between gap-2 text-xs">
                            <span className="text-foreground truncate">
                                {item.label}
                                {!item.required && (
                                    <span className="ml-1 text-[10px] text-muted-foreground">(optional)</span>
                                )}
                            </span>
                            <ModalityChip status={item.status} pct={item.pct} detail={item.detail} />
                        </li>
                    ))}
                </ul>
            </section>

            {/* Section 4: Reliability Assessment */}
            <section className="rounded-lg border bg-card p-3 space-y-2.5" aria-labelledby="ai-rel-heading">
                <div className="flex flex-col items-start gap-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2 w-full">
                        <h3 id="ai-rel-heading" className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                            Reliability Assessment
                        </h3>
                        {latestAny && (
                            <ReliabilityBadge tier={latestAny.reliability_tier} compact />
                        )}
                    </div>
                    {latestAny && (
                        <p className="text-[10px] text-muted-foreground font-mono break-words leading-snug">
                            {latestAny.model_id} · {latestAny.target_variable} · {formatSourceBadge(getSourceMode(latestAny, latestAnyJob)).shortLabel}
                        </p>
                    )}
                </div>

                {latestAny ? (
                    <div className="space-y-2 text-[11px]">
                        <p className="text-muted-foreground leading-relaxed">
                            {(TIER_STYLES[latestAny.reliability_tier] ?? TIER_STYLES.WITHHELD_UNRELIABLE).explanation}
                        </p>
                        <div className="rounded border border-border bg-muted/40 p-2 space-y-1">
                            <p className="font-medium text-foreground">
                                Calibrated Prediction Interval: <span className="font-mono">Unavailable</span>
                            </p>
                            <p className="text-muted-foreground">
                                Calibrated confidence percentages are never fabricated. Real uncertainty calibration awaits independent prospective soil samples (Gate 10 & Gate 15 BLOCKED).
                            </p>
                        </div>

                        {latestAny.spatial_compatibility_json?.tier && (
                            <div className="space-y-0.5">
                                <p className="font-medium text-foreground">
                                    Spatial compatibility:{" "}
                                    <span className="font-mono text-[10px]">{latestAny.spatial_compatibility_json.tier}</span>
                                </p>
                                <p className="text-muted-foreground">
                                    Anchor clearance: {latestAny.spatial_compatibility_json.effective_clearance_m ?? "-"} m
                                    {" · "}Native 100 m TIRS equiv:{" "}
                                    {latestAny.spatial_compatibility_json.native_tirs_100m_px_equiv ?? "-"} px
                                </p>
                            </div>
                        )}

                        {latestAny.ood_warnings_json && (
                            <div className="space-y-0.5">
                                <p className="font-medium text-foreground">
                                    Distribution-shift check:{" "}
                                    <span className={latestAny.ood_warnings_json.is_ood_flagged ? "text-warning" : "text-success"}>
                                        {latestAny.ood_warnings_json.is_ood_flagged ? "Flagged" : "Within training envelope"}
                                    </span>
                                </p>
                                <p className="text-muted-foreground font-mono text-[10px]">
                                    max |z|={latestAny.ood_warnings_json.max_abs_z ?? "-"} · Mahalanobis={latestAny.ood_warnings_json.mahalanobis_dist ?? "-"} (p99 {latestAny.ood_warnings_json.mahalanobis_p99_threshold ?? "-"})
                                </p>
                            </div>
                        )}

                        {(latestAny.reliability_flags_json?.length ?? 0) > 0 && (
                            <ul className="space-y-1 border-t pt-2">
                                {latestAny.reliability_flags_json!.map((fl) => (
                                    <li key={fl} className="text-[11px] text-muted-foreground">
                                        <span className="font-mono text-[10px] text-foreground">{fl}</span>
                                        {FLAG_DESCRIPTIONS[fl] ? `: ${FLAG_DESCRIPTIONS[fl]}` : ""}
                                    </li>
                                ))}
                            </ul>
                        )}
                    </div>
                ) : (
                    <p className="text-[11px] text-muted-foreground">
                        Run an experimental prediction to inspect OOD diagnostics, modality coverage, spatial compatibility, and safety-policy flags.
                    </p>
                )}
            </section>

            {/* Section 5: Separate Source-Labelled Soil Comparison */}
            <section className="rounded-lg border bg-card p-3 space-y-2" aria-labelledby="ai-compare-heading">
                <div className="flex items-center gap-1.5">
                    <Database className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
                    <h3 id="ai-compare-heading" className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                        Separate Soil Reference Sources
                    </h3>
                </div>
                <p className="text-[11px] text-muted-foreground">
                    Sources have different depths, dates, and spatial support. Differences are intentionally not subtracted or merged.
                </p>

                <div className="space-y-1.5 text-[11px]">
                    <SourceCard
                        title="AgriFusion AI Estimate"
                        badge={latestAny ? formatSourceBadge(getSourceMode(latestAny, latestAnyJob)).shortLabel : "Offline Demo"}
                        detail={
                            latestPh || latestOc
                                ? `pH: ${latestPh?.display_eligible && latestPh.predicted_value != null ? `${latestPh.predicted_value.toFixed(2)} (${latestPh.model_id})` : "N/A / Suppressed"} · OC: ${latestOc?.display_eligible && latestOc.predicted_value != null ? `${latestOc.predicted_value.toFixed(3)}% (${latestOc.model_id})` : "N/A / Suppressed"}`
                                : "No offline demo prediction recorded yet."
                        }
                        meta={`Pre-packaged offline dev fixture (NOT live satellite data for ${field.name}) · pH ref ${latestPh?.reference_date || "-"} · OC ref ${latestOc?.reference_date || "-"}`}
                    />
                    <SourceCard
                        title="SoilGrids 250 m"
                        badge="Modeled"
                        detail={
                            soilGrids
                                ? `Avg pH: ${soilGrids.avg_ph != null ? soilGrids.avg_ph.toFixed(2) : "-"} · Topsoil SOC stock: ${soilGrids.topsoil_soc_stock_t_ha != null ? `${soilGrids.topsoil_soc_stock_t_ha.toFixed(1)} t/ha` : "-"}`
                                : "Not fetched for this field."
                        }
                        meta="ISRIC 250 m global modeled estimate (SOC stock t/ha != % OC)"
                    />
                    <SourceCard
                        title="India SHC / SLUSI"
                        badge="Regional"
                        detail={
                            shcContext
                                ? `${shcContext.slusi_sample_count} nearby GPS records · Nearest ${shcContext.nearest_sample_km != null ? `${shcContext.nearest_sample_km.toFixed(1)} km` : "-"}`
                                : "No nearby SHC summary loaded."
                        }
                        meta="CC0-1.0 nearby reference samples (NOT measurements of this field)"
                    />
                    <SourceCard
                        title="ISRIC WoSIS India"
                        badge="Reference"
                        detail={
                            wosisNearby && wosisNearby.count > 0
                                ? `${wosisNearby.count} regional profiles within ${wosisNearby.radius_km} km`
                                : "No regional WoSIS profiles returned."
                        }
                        meta="Historical lab profiles with positional uncertainty metadata"
                    />
                </div>
            </section>

            {/* Section 6: Prediction History */}
            <section className="rounded-lg border bg-card p-3 space-y-2.5" aria-labelledby="ai-history-heading">
                <h3 id="ai-history-heading" className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    Prediction History ({filteredPredictions.length})
                </h3>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <select
                        aria-label="Filter history by model"
                        value={filterModel}
                        onChange={(e) => setFilterModel(e.target.value)}
                        className="h-8 rounded-md border border-input bg-background px-2 text-xs"
                    >
                        <option value="all">All models</option>
                        {Array.from(new Set(predictions.map((p) => p.model_id))).map((mid) => (
                            <option key={mid} value={mid}>{mid}</option>
                        ))}
                    </select>
                    <Input
                        aria-label="Filter history by date"
                        type="date"
                        value={filterDate}
                        onChange={(e) => setFilterDate(e.target.value)}
                        className="h-8 text-xs"
                    />
                </div>

                {comparableSeriesCount < 2 && filteredPredictions.length > 0 && (
                    <p className="text-[10px] text-muted-foreground italic">
                        Trend chart hidden: requires at least 2 comparable display-eligible predictions for the same model and target (no synthetic series generated).
                    </p>
                )}

                {filteredPredictions.length === 0 ? (
                    <p className="text-[11px] text-muted-foreground py-2 text-center">
                        No prediction records match the current filters.
                    </p>
                ) : (
                    <div className="space-y-2">
                        {filteredPredictions.map((p) => {
                            const expanded = expandedPredId === p.id;
                            const style = TIER_STYLES[p.reliability_tier] ?? TIER_STYLES.WITHHELD_UNRELIABLE;
                            const linkedJob = jobs.find((j) => j.id === p.job_id);
                            const mode = getSourceMode(p, linkedJob);
                            const modeBadge = formatSourceBadge(mode);
                            const sig = `${p.model_id}|${p.target_variable}|${mode}|${p.model_checksum_sha256_prefix16}|${p.predicted_value ?? "suppressed"}`;
                            const exactSig = `${sig}|${p.reference_date ?? ""}`;
                            const isRepeatRun = (historyAnnotations.bySig.get(sig) ?? 0) > 1;
                            const isExactRepeat = (historyAnnotations.byExactSig.get(exactSig) ?? 0) > 1;
                            const isMultitaskPair = (historyAnnotations.byJob.get(p.job_id) ?? 0) > 1;
                            return (
                                <div key={p.id} className="rounded-md border p-2.5 text-[11px] space-y-1.5">
                                    <div className="flex flex-col gap-1.5">
                                        <div className="flex items-start justify-between gap-2">
                                            <p className="font-mono text-[10px] font-medium break-all leading-snug">{p.model_id}</p>
                                            <ReliabilityBadge tier={p.reliability_tier} compact />
                                        </div>
                                        <div className="flex flex-wrap items-center gap-1">
                                            <span className={cn("rounded border px-1.5 py-0.5 text-[9px] font-mono whitespace-nowrap", modeBadge.className)}>
                                                {modeBadge.label}
                                            </span>
                                            {isMultitaskPair && (
                                                <span className="rounded border border-border bg-muted px-1.5 py-0.5 text-[9px] text-muted-foreground whitespace-nowrap">
                                                    Multitask head (same job)
                                                </span>
                                            )}
                                            {isRepeatRun && (
                                                <span className="rounded border border-warning/30 bg-warning-subtle px-1.5 py-0.5 text-[9px] text-warning whitespace-nowrap">
                                                    {isExactRepeat ? "Repeated submission (same input)" : "Repeated demo output (diff ref date)"}
                                                </span>
                                            )}
                                        </div>
                                        <div>
                                            <p className="text-foreground font-semibold">
                                                {p.target_variable === "ph_clean" ? "Soil pH" : "Organic Carbon"}:{" "}
                                                {p.display_eligible && p.predicted_value != null
                                                    ? p.target_variable === "ph_clean"
                                                        ? `${p.predicted_value.toFixed(2)}`
                                                        : `${p.predicted_value.toFixed(3)} % OC`
                                                    : "Suppressed / Withheld"}
                                            </p>
                                            <p className="text-[10px] text-muted-foreground">
                                                {formatDate(p.created_at, true)} · Job <span className="font-mono">{p.job_id.slice(0, 8)}</span> (<span className="font-mono">{linkedJob?.status ?? "-"}</span>)
                                            </p>
                                        </div>
                                    </div>
                                    <button
                                        type="button"
                                        onClick={() => setExpandedPredId(expanded ? null : p.id)}
                                        className="inline-flex items-center gap-1 text-[10px] font-medium text-primary hover:underline focus:outline-none focus:ring-2 focus:ring-primary rounded"
                                    >
                                        {expanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                                        {expanded ? "Hide details" : "View details"}
                                    </button>
                                    {expanded && (
                                        <div className="border-t pt-2 space-y-1 text-[10px] text-muted-foreground">
                                            <p>Source mode: <span className="font-mono text-foreground">{modeBadge.label}</span></p>
                                            <p>Job ID: <code className="font-mono text-foreground">{p.job_id}</code></p>
                                            <p>Idempotency key: <code className="font-mono text-foreground break-all">{linkedJob?.idempotency_key ?? "-"}</code></p>
                                            <p>Checksum prefix: <code className="font-mono text-foreground">{p.model_checksum_sha256_prefix16}</code></p>
                                            <p>Unit: <span className="text-foreground">{formatOutputUnit(p.output_unit, p.target_variable)}</span></p>
                                            <p>Ref date: <span className="font-mono text-foreground">{p.reference_date || "-"}</span></p>
                                            <p>Latency: <span className="font-mono text-foreground">{p.execution_latency_ms != null ? `${p.execution_latency_ms.toFixed(1)} ms` : "-"}</span></p>
                                            <p>Policy note: {style.explanation}</p>
                                            {(p.suppression_reasons_json?.length ?? 0) > 0 && (
                                                <p className="text-danger">Suppressed: {p.suppression_reasons_json!.join(", ")}</p>
                                            )}
                                            <p>Calibrated interval: <span className="font-mono">null (Gate 10 BLOCKED)</span></p>
                                        </div>
                                    )}
                                </div>
                            );
                        })}
                    </div>
                )}
            </section>

            {/* Section 7: Plain-Language Scientific Guide */}
            <details className="rounded-lg border bg-card p-3 text-[11px] group">
                <summary className="flex items-center gap-1.5 cursor-pointer font-semibold text-xs text-foreground list-none focus:outline-none focus:ring-2 focus:ring-primary rounded">
                    <HelpCircle className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
                    Understanding Experimental AI Soil Estimates
                    <ChevronDown className="h-3.5 w-3.5 ml-auto text-muted-foreground transition-transform group-open:rotate-180" />
                </summary>
                <div className="mt-2.5 space-y-2 text-muted-foreground leading-relaxed">
                    <p><strong className="text-foreground">Soil pH:</strong> Measures acidity or alkalinity (pH units; public SHC training records do not specify per-sample extraction ratio such as 1:2 vs 1:2.5). Most crops prefer roughly 6.0–7.5.</p>
                    <p><strong className="text-foreground">Organic Carbon (% OC):</strong> Percentage of topsoil organic carbon by weight — <em>not</em> carbon stock in t/ha.</p>
                    <p><strong className="text-foreground">How estimates work:</strong> Frozen models combine historical weather, terrain, and satellite indices trained on India SHC point samples. They output regression metrics (MAE, RMSE, R²), not classification accuracy.</p>
                    <p><strong className="text-foreground">Why reliability varies:</strong> Missing cloud-free scenes, small/narrow fields, or unusual climate conditions trigger warnings or suppress numeric output.</p>
                    <p><strong className="text-foreground">Why lab testing is required:</strong> Regional satellite signals cannot capture localized liming, manure, or soil chemistry. Confirm with an accredited soil laboratory before making input decisions.</p>
                </div>
            </details>
        </div>
    );
}

function PredictionResultCard({
    title,
    unit,
    prediction,
    linkedJob,
    decimals,
}: {
    title: string;
    unit: string;
    prediction: AiSoilPredictionOut | null;
    linkedJob: AiSoilPredictionJobOut | null;
    decimals: number;
}) {
    const allowed = Boolean(prediction?.display_eligible && prediction.predicted_value != null);
    const modeBadge = prediction ? formatSourceBadge(getSourceMode(prediction, linkedJob)) : null;
    return (
        <div className="rounded-md border bg-muted/20 p-2.5 space-y-1">
            <div className="flex items-start justify-between gap-1.5">
                <p className="text-[11px] font-medium text-muted-foreground">{title}</p>
                {modeBadge && (
                    <span className={cn("rounded border px-1 py-0 text-[9px] font-mono shrink-0", modeBadge.className)}>
                        {modeBadge.shortLabel}
                    </span>
                )}
            </div>
            <p className="text-lg font-bold font-mono tracking-tight text-foreground">
                {allowed
                    ? prediction!.predicted_value!.toFixed(decimals)
                    : prediction
                        ? "Suppressed"
                        : "—"}
            </p>
            <p className="text-[10px] text-muted-foreground leading-tight">{unit}</p>
            {prediction && (
                <div className="pt-1.5 border-t border-border/60 space-y-1">
                    <ReliabilityBadge tier={prediction.reliability_tier} compact />
                    <p className="font-mono text-[9.5px] text-foreground truncate" title={prediction.model_id}>
                        Model: {prediction.model_id}
                    </p>
                    <p className="text-[9.5px] text-muted-foreground">
                        Ref: <span className="font-mono text-foreground">{prediction.reference_date || "-"}</span>
                        {" · "}
                        {formatDate(prediction.created_at, true)}
                    </p>
                </div>
            )}
        </div>
    );
}

function ReliabilityBadge({ tier, compact = false }: { tier: string; compact?: boolean }) {
    const s = TIER_STYLES[tier] ?? TIER_STYLES.WITHHELD_UNRELIABLE;
    const Icon =
        tier === "EXPERIMENTAL_ELIGIBLE"
            ? ShieldCheck
            : tier === "EXPERIMENTAL_CAUTION"
                ? AlertTriangle
                : ShieldAlert;
    return (
        <span
            className={cn(
                "inline-flex items-center gap-1 rounded-full border font-medium shrink-0",
                compact ? "px-1.5 py-0.5 text-[9px]" : "px-2 py-0.5 text-[10px]",
                s.badgeClass,
            )}
        >
            <Icon className={compact ? "h-2.5 w-2.5" : "h-3 w-3"} aria-hidden="true" />
            {s.label}
        </span>
    );
}

function ModalityChip({
    status,
    pct,
    detail,
}: {
    status: "available" | "missing" | "not_required" | "awaiting" | "unavailable";
    pct: number | null;
    detail?: string;
}) {
    if (status === "available") {
        return (
            <span className="inline-flex items-center gap-1 rounded-full border border-success/30 bg-success-subtle px-2 py-0.5 text-[10px] font-medium text-success shrink-0">
                <CheckCircle2 className="h-2.5 w-2.5" aria-hidden="true" />
                {detail ?? (pct != null ? `${pct}%` : "Present")}
            </span>
        );
    }
    if (status === "missing") {
        return (
            <span className="inline-flex items-center gap-1 rounded-full border border-warning/30 bg-warning-subtle px-2 py-0.5 text-[10px] font-medium text-warning shrink-0">
                <AlertTriangle className="h-2.5 w-2.5" aria-hidden="true" />
                Missing
            </span>
        );
    }
    if (status === "not_required") {
        return (
            <span className="rounded-full border border-border bg-muted px-2 py-0.5 text-[10px] text-muted-foreground shrink-0">
                Not required
            </span>
        );
    }
    return (
        <span className="rounded-full border border-border bg-muted/40 px-2 py-0.5 text-[10px] text-muted-foreground shrink-0">
            {status === "awaiting" ? "Awaiting run" : "Unavailable"}
        </span>
    );
}

function SourceCard({
    title,
    badge,
    detail,
    meta,
}: {
    title: string;
    badge: string;
    detail: string;
    meta: string;
}) {
    return (
        <div className="rounded-md border p-2 space-y-0.5 bg-background/60">
            <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-foreground">{title}</span>
                <span className="rounded border border-border bg-muted px-1.5 py-0.5 text-[9px] font-mono text-muted-foreground">
                    {badge}
                </span>
            </div>
            <p className="text-foreground">{detail}</p>
            <p className="text-[10px] text-muted-foreground">{meta}</p>
        </div>
    );
}
