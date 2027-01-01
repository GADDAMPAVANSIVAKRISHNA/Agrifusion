"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import {
    landsatApi,
    jobsApi,
    type LandsatObservation,
    type LandsatTimeSeriesResponse,
    type NdviJob,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import { toast } from "sonner";
import { useTranslations } from "next-intl";
import {
    AlertTriangle,
    Eye,
    EyeOff,
    Info,
    Loader2,
    RefreshCw,
    Thermometer,
} from "lucide-react";

const LandsatChart = dynamic(() => import("@/components/charts/landsat-chart"), {
    ssr: false,
    loading: () => <Skeleton className="h-[200px] w-full rounded-md" />,
});

export type LandsatLayerKey = "RGB" | "NDVI" | "NDMI" | "LST";

export interface ActiveLandsatTile {
    tileUrl: string;
    layerKey: LandsatLayerKey;
    date: string;
    platformLabel: string;
}

interface LandsatTabProps {
    fieldId: string;
    onShowLandsatLayer?: (tile: ActiveLandsatTile | null) => void;
}

function formatPlatform(plat: string) {
    if (plat === "landsat-8") return "Landsat 8";
    if (plat === "landsat-9") return "Landsat 9";
    return plat;
}

export default function LandsatTab({ fieldId, onShowLandsatLayer }: LandsatTabProps) {
    const t = useTranslations("landsat");

    const [data, setData] = useState<LandsatTimeSeriesResponse | null>(null);
    const [loading, setLoading] = useState(true);
    const [platformFilter, setPlatformFilter] = useState<string>("all");
    const [chartMode, setChartMode] = useState<"thermal" | "indices">("thermal");
    const [mapLayerKey, setMapLayerKey] = useState<LandsatLayerKey>("LST");
    const [selectedDate, setSelectedDate] = useState<string | null>(null);
    const [layerVisible, setLayerVisible] = useState(true);

    const [triggering, setTriggering] = useState(false);
    const [activeJob, setActiveJob] = useState<NdviJob | null>(null);
    const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

    const loadData = useCallback(async () => {
        setLoading(true);
        try {
            const res = await landsatApi.timeseries(fieldId, {
                platform: platformFilter === "all" ? undefined : platformFilter,
                limit: 120,
            });
            setData(res);
            if (res.items.length > 0) {
                const latestValid =
                    [...res.items].reverse().find((x) => (x.clear_pixel_count ?? 0) > 0) ??
                    res.items[res.items.length - 1];
                setSelectedDate((prev) =>
                    prev && res.items.some((x) => x.acquisition_date === prev)
                        ? prev
                        : latestValid.acquisition_date,
                );
            } else {
                setSelectedDate(null);
            }
        } catch {
            // Leave empty state cleanly
        } finally {
            setLoading(false);
        }
    }, [fieldId, platformFilter]);

    useEffect(() => {
        loadData();
    }, [loadData]);

    useEffect(() => {
        return () => {
            if (pollRef.current) clearInterval(pollRef.current);
        };
    }, []);

    // Push active Landsat tile overlay to FieldMap
    useEffect(() => {
        if (!onShowLandsatLayer) return;
        if (!data || !layerVisible || !selectedDate) {
            onShowLandsatLayer(null);
            return;
        }
        const obs = data.items.find((o) => o.acquisition_date === selectedDate);
        if (!obs || (obs.clear_pixel_count ?? 0) === 0) {
            onShowLandsatLayer(null);
            return;
        }
        const tileUrl =
            mapLayerKey === "RGB"
                ? obs.rgb_tile_url
                : mapLayerKey === "NDVI"
                    ? obs.ndvi_tile_url
                    : mapLayerKey === "NDMI"
                        ? obs.ndmi_tile_url
                        : obs.lst_tile_url;
        if (!tileUrl) {
            onShowLandsatLayer(null);
            return;
        }
        onShowLandsatLayer({
            tileUrl,
            layerKey: mapLayerKey,
            date: obs.acquisition_date,
            platformLabel: formatPlatform(obs.platform),
        });
    }, [data, layerVisible, selectedDate, mapLayerKey, onShowLandsatLayer]);

    const handleFetchLandsat = async () => {
        setTriggering(true);
        try {
            const resp = await landsatApi.triggerJob(fieldId, { max_cloud_cover: 80 });
            toast.info(t("jobQueued"));
            if (pollRef.current) clearInterval(pollRef.current);
            pollRef.current = setInterval(async () => {
                try {
                    const job = await jobsApi.get(resp.job_id);
                    setActiveJob(job);
                    if (job.status === "completed") {
                        if (pollRef.current) clearInterval(pollRef.current);
                        pollRef.current = null;
                        setActiveJob(null);
                        setTriggering(false);
                        toast.success(t("jobComplete"));
                        loadData();
                    } else if (job.status === "failed") {
                        if (pollRef.current) clearInterval(pollRef.current);
                        pollRef.current = null;
                        setActiveJob(null);
                        setTriggering(false);
                        toast.error(job.error || t("jobFailed"));
                    }
                } catch {
                    // keep polling
                }
            }, 2500);
        } catch (err: any) {
            toast.error(err?.detail || t("jobFailed"));
            setTriggering(false);
        }
    };

    const items: LandsatObservation[] = data?.items ?? [];
    const activeObs =
        items.find((o) => o.acquisition_date === selectedDate) ?? items[items.length - 1] ?? null;

    return (
        <div className="space-y-4">
            {/* Header & Fetch action */}
            <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                    <Thermometer className="h-4 w-4 text-primary" />
                    <h3 className="text-sm font-semibold">{t("title")}</h3>
                </div>
                <Button
                    size="sm"
                    variant="outline"
                    className="h-7 text-xs gap-1.5"
                    onClick={handleFetchLandsat}
                    disabled={triggering || !!activeJob}
                >
                    {triggering || activeJob ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                    ) : (
                        <RefreshCw className="h-3 w-3" />
                    )}
                    {t("fetchBtn")}
                </Button>
            </div>

            {activeJob && (
                <div className="rounded-lg border bg-surface-2 px-3 py-2 text-xs text-muted-foreground flex items-center gap-2">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
                    <span>Landsat C2 L2 job: {activeJob.status}...</span>
                </div>
            )}

            {/* Small-field native thermal resolution advisory (< 3 ha / < 3 independent 100 m pixels) */}
            {(data?.small_field_thermal_warning || activeObs?.small_field_thermal_warning) && (
                <div className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-[11px] text-amber-800 dark:text-amber-300">
                    <AlertTriangle className="h-4 w-4 mt-0.5 shrink-0" />
                    <div className="space-y-0.5">
                        <p className="font-semibold">{t("smallFieldWarningTitle")}</p>
                        <p>
                            {t("smallFieldWarningBody", {
                                areaHa: data?.field_area_ha != null ? data.field_area_ha.toFixed(2) : "—",
                                thermalPx:
                                    activeObs?.independent_thermal_pixels_est != null
                                        ? activeObs.independent_thermal_pixels_est.toFixed(2)
                                        : "< 3",
                            })}
                        </p>
                    </div>
                </div>
            )}

            {loading ? (
                <div className="space-y-2.5">
                    <Skeleton className="h-16 w-full rounded-lg" />
                    <Skeleton className="h-[200px] w-full rounded-lg" />
                </div>
            ) : items.length === 0 ? (
                <div className="rounded-lg border border-dashed p-5 text-center space-y-2">
                    <Thermometer className="h-7 w-7 mx-auto text-muted-foreground/60" />
                    <p className="text-xs font-medium">{t("noData")}</p>
                    <p className="text-[11px] text-muted-foreground">{t("noDataDesc")}</p>
                </div>
            ) : (
                <>
                    {/* Platform filter + Overlay toggle */}
                    <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap gap-1">
                            <button
                                type="button"
                                onClick={() => setPlatformFilter("all")}
                                className={cn(
                                    "px-2 py-0.5 rounded text-[11px] border transition-colors",
                                    platformFilter === "all"
                                        ? "bg-primary text-primary-foreground border-primary"
                                        : "bg-card text-muted-foreground hover:bg-surface-2",
                                )}
                            >
                                {t("platformAll")} ({data?.count ?? items.length})
                            </button>
                            {data?.platforms_present?.map((p) => (
                                <button
                                    key={p.platform}
                                    type="button"
                                    onClick={() => setPlatformFilter(p.platform)}
                                    className={cn(
                                        "px-2 py-0.5 rounded text-[11px] border transition-colors",
                                        platformFilter === p.platform
                                            ? "bg-primary text-primary-foreground border-primary"
                                            : "bg-card text-muted-foreground hover:bg-surface-2",
                                    )}
                                >
                                    {formatPlatform(p.platform)} ({p.count})
                                </button>
                            ))}
                        </div>

                        <button
                            type="button"
                            onClick={() => setLayerVisible((v) => !v)}
                            className="inline-flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
                        >
                            {layerVisible ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                            {layerVisible ? t("hideOverlay") : t("showOverlay")}
                        </button>
                    </div>

                    {/* Map overlay switcher: RGB (30m) | NDVI (30m) | NDMI (30m) | LST °C (100m->30m) */}
                    <div className="grid grid-cols-4 gap-1 rounded-lg bg-surface-2 p-1">
                        {(["RGB", "NDVI", "NDMI", "LST"] as LandsatLayerKey[]).map((k) => (
                            <button
                                key={k}
                                type="button"
                                onClick={() => {
                                    setMapLayerKey(k);
                                    setLayerVisible(true);
                                }}
                                className={cn(
                                    "rounded py-1 text-[11px] font-medium transition-colors",
                                    mapLayerKey === k
                                        ? "bg-background text-foreground shadow-sm"
                                        : "text-muted-foreground hover:text-foreground",
                                )}
                            >
                                {k === "LST" ? "LST (°C)" : k}
                            </button>
                        ))}
                    </div>

                    {/* Selected acquisition KPI card */}
                    {activeObs && (
                        <div className="rounded-lg border bg-card p-3 space-y-2.5">
                            <div className="flex items-center justify-between text-xs">
                                <span className="font-semibold font-mono">{activeObs.acquisition_date}</span>
                                <span className="text-[11px] text-muted-foreground font-mono">
                                    {formatPlatform(activeObs.platform)}
                                    {activeObs.wrs_path != null && activeObs.wrs_row != null
                                        ? ` · WRS ${activeObs.wrs_path}/${activeObs.wrs_row}`
                                        : ""}
                                </span>
                            </div>

                            <div className="grid grid-cols-4 gap-2 text-center">
                                <div className="rounded bg-surface-2 p-2">
                                    <div className="text-[10px] text-muted-foreground">LST Mean</div>
                                    <div className="text-sm font-semibold tabular-nums">
                                        {activeObs.lst_c_mean != null
                                            ? `${activeObs.lst_c_mean.toFixed(1)}°C`
                                            : "—"}
                                    </div>
                                    {activeObs.delta_lst_c != null && (
                                        <div
                                            className={cn(
                                                "text-[10px] tabular-nums",
                                                activeObs.delta_lst_c <= 0 ? "text-success" : "text-warning",
                                            )}
                                        >
                                            {activeObs.delta_lst_c >= 0 ? "+" : ""}
                                            {activeObs.delta_lst_c.toFixed(1)}°C
                                        </div>
                                    )}
                                </div>
                                <div className="rounded bg-surface-2 p-2">
                                    <div className="text-[10px] text-muted-foreground">NDVI</div>
                                    <div className="text-sm font-semibold tabular-nums">
                                        {activeObs.ndvi_mean != null ? activeObs.ndvi_mean.toFixed(3) : "—"}
                                    </div>
                                    {activeObs.delta_ndvi != null && (
                                        <div
                                            className={cn(
                                                "text-[10px] tabular-nums",
                                                activeObs.delta_ndvi >= 0 ? "text-success" : "text-warning",
                                            )}
                                        >
                                            {activeObs.delta_ndvi >= 0 ? "+" : ""}
                                            {activeObs.delta_ndvi.toFixed(3)}
                                        </div>
                                    )}
                                </div>
                                <div className="rounded bg-surface-2 p-2">
                                    <div className="text-[10px] text-muted-foreground">NDMI</div>
                                    <div className="text-sm font-semibold tabular-nums">
                                        {activeObs.ndmi_mean != null ? activeObs.ndmi_mean.toFixed(3) : "—"}
                                    </div>
                                </div>
                                <div className="rounded bg-surface-2 p-2">
                                    <div className="text-[10px] text-muted-foreground">BSI</div>
                                    <div className="text-sm font-semibold tabular-nums">
                                        {activeObs.bsi_mean != null ? activeObs.bsi_mean.toFixed(3) : "—"}
                                    </div>
                                </div>
                            </div>

                            {/* Secondary indices + QA + resolution badges */}
                            <div className="flex flex-wrap gap-1.5 text-[10px]">
                                {activeObs.thermal_stress_proxy && (
                                    <span className="px-2 py-0.5 rounded bg-warning/15 text-amber-800 dark:text-amber-300 capitalize">
                                        {activeObs.thermal_stress_proxy.replace(/_/g, " ")}
                                    </span>
                                )}
                                {activeObs.st_qa_kelvin_mean != null && (
                                    <span className="px-2 py-0.5 rounded bg-muted text-muted-foreground tabular-nums">
                                        ST_QA ±{activeObs.st_qa_kelvin_mean.toFixed(2)} K
                                    </span>
                                )}
                                {activeObs.valid_pixel_pct != null && (
                                    <span className="px-2 py-0.5 rounded bg-muted text-muted-foreground tabular-nums">
                                        {activeObs.valid_pixel_pct.toFixed(0)}% clear px ·{" "}
                                        {activeObs.cloud_cover_scene_pct?.toFixed(0) ?? "—"}% scene cloud
                                    </span>
                                )}
                                <span className="px-2 py-0.5 rounded bg-info-subtle text-info tabular-nums">
                                    {activeObs.optical_resolution_m}m opt / {activeObs.thermal_native_resolution_m}m native TIRS
                                </span>
                            </div>
                        </div>
                    )}

                    {/* Time-series chart with thermal vs vegetation mode switcher */}
                    <section className="space-y-1.5">
                        <div className="flex items-center justify-between">
                            <h4 className="text-xs font-semibold">{t("timeSeries")}</h4>
                            <div className="flex gap-1 rounded border bg-surface-2 p-0.5 text-[10px]">
                                <button
                                    type="button"
                                    onClick={() => setChartMode("thermal")}
                                    className={cn(
                                        "px-2 py-0.5 rounded",
                                        chartMode === "thermal"
                                            ? "bg-background shadow-sm font-medium"
                                            : "text-muted-foreground",
                                    )}
                                >
                                    LST (°C)
                                </button>
                                <button
                                    type="button"
                                    onClick={() => setChartMode("indices")}
                                    className={cn(
                                        "px-2 py-0.5 rounded",
                                        chartMode === "indices"
                                            ? "bg-background shadow-sm font-medium"
                                            : "text-muted-foreground",
                                    )}
                                >
                                    NDVI / NDMI / BSI
                                </button>
                            </div>
                        </div>
                        <div className="rounded-lg border bg-card p-2">
                            <LandsatChart
                                observations={items}
                                mode={chartMode}
                                selectedDate={selectedDate}
                                onDateSelect={(d) => {
                                    setSelectedDate(d);
                                    setLayerVisible(true);
                                }}
                                height={195}
                            />
                        </div>
                    </section>

                    {/* Acquisition history list */}
                    <section className="space-y-1.5">
                        <h4 className="text-xs font-semibold">
                            {t("acquisitions")} ({items.length})
                        </h4>
                        <div className="rounded-lg border bg-card max-h-40 overflow-y-auto divide-y text-[10px] tabular-nums">
                            {items
                                .slice()
                                .reverse()
                                .map((o) => (
                                    <button
                                        key={o.id}
                                        type="button"
                                        onClick={() => {
                                            setSelectedDate(o.acquisition_date);
                                            setLayerVisible(true);
                                        }}
                                        className={cn(
                                            "w-full flex items-center justify-between px-2.5 py-1.5 text-left hover:bg-surface-2 transition-colors",
                                            selectedDate === o.acquisition_date && "bg-primary-subtle font-medium",
                                        )}
                                    >
                                        <span>
                                            {o.acquisition_date} · {o.platform === "landsat-8" ? "L8" : "L9"} ·{" "}
                                            {o.valid_pixel_pct?.toFixed(0) ?? "0"}% px
                                        </span>
                                        <span className="text-muted-foreground">
                                            {o.lst_c_mean != null ? `${o.lst_c_mean.toFixed(1)}°C` : "masked"} · NDVI{" "}
                                            {o.ndvi_mean?.toFixed(2) ?? "—"} · NDMI{" "}
                                            {o.ndmi_mean?.toFixed(2) ?? "—"}
                                        </span>
                                    </button>
                                ))}
                        </div>
                    </section>
                </>
            )}

            {/* Source, Resolution & Scientific Limitations */}
            <div className="flex items-start gap-2 rounded-lg border bg-info-subtle p-2.5 text-[10px] text-info">
                <Info className="h-3.5 w-3.5 mt-0.5 shrink-0" />
                <div className="space-y-0.5">
                    <p className="font-medium">{t("sourceNote")}</p>
                    <p>{data?.scientific_disclaimer ?? t("scientificLimit")}</p>
                </div>
            </div>
        </div>
    );
}
