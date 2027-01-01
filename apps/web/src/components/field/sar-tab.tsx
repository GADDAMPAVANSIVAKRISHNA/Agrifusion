"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import {
    sarApi,
    jobsApi,
    type NdviJob,
    type SarObservation,
    type SarTimeSeriesResponse,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import { toast } from "sonner";
import { useTranslations } from "next-intl";
import { Loader2, Radio, RefreshCw, Info, Eye, EyeOff } from "lucide-react";

const SarChart = dynamic(() => import("@/components/charts/sar-chart"), {
    ssr: false,
    loading: () => <Skeleton className="h-[200px] w-full rounded-md" />,
});

export type SarLayerKey = "VV" | "VH" | "RVI";

export interface ActiveSarTile {
    tileUrl: string;
    layerKey: SarLayerKey;
    date: string;
    orbitLabel: string;
}

interface SarTabProps {
    fieldId: string;
    onShowSarLayer?: (tile: ActiveSarTile | null) => void;
}

export default function SarTab({ fieldId, onShowSarLayer }: SarTabProps) {
    const t = useTranslations("radar");

    const [data, setData] = useState<SarTimeSeriesResponse | null>(null);
    const [loading, setLoading] = useState(true);
    const [orbitFilter, setOrbitFilter] = useState<string>("all");
    const [chartMode, setChartMode] = useState<"backscatter" | "rvi">("backscatter");
    const [mapLayerKey, setMapLayerKey] = useState<SarLayerKey>("VV");
    const [selectedDate, setSelectedDate] = useState<string | null>(null);
    const [layerVisible, setLayerVisible] = useState(true);

    const [triggering, setTriggering] = useState(false);
    const [activeJob, setActiveJob] = useState<NdviJob | null>(null);
    const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

    const loadData = useCallback(async () => {
        setLoading(true);
        try {
            const res = await sarApi.timeseries(fieldId, {
                orbit_state: orbitFilter === "all" ? undefined : orbitFilter,
                limit: 120,
            });
            setData(res);
            if (res.items.length > 0) {
                const latest = res.items[res.items.length - 1];
                setSelectedDate((prev) =>
                    prev && res.items.some((x) => x.acquisition_date === prev)
                        ? prev
                        : latest.acquisition_date,
                );
            } else {
                setSelectedDate(null);
            }
        } catch {
            // Leave empty state cleanly
        } finally {
            setLoading(false);
        }
    }, [fieldId, orbitFilter]);

    useEffect(() => {
        loadData();
    }, [loadData]);

    useEffect(() => {
        return () => {
            if (pollRef.current) clearInterval(pollRef.current);
        };
    }, []);

    // Push active SAR COG tile overlay to FieldMap
    useEffect(() => {
        if (!onShowSarLayer) return;
        if (!data || !layerVisible || !selectedDate) {
            onShowSarLayer(null);
            return;
        }
        const obs = data.items.find((o) => o.acquisition_date === selectedDate);
        if (!obs) {
            onShowSarLayer(null);
            return;
        }
        const tileUrl =
            mapLayerKey === "VV"
                ? obs.vv_tile_url
                : mapLayerKey === "VH"
                    ? obs.vh_tile_url
                    : obs.rvi_tile_url;
        if (!tileUrl) {
            onShowSarLayer(null);
            return;
        }
        const orbitLabel = `${obs.orbit_state.toUpperCase()}${obs.relative_orbit != null ? ` #${obs.relative_orbit}` : ""}`;
        onShowSarLayer({
            tileUrl,
            layerKey: mapLayerKey,
            date: obs.acquisition_date,
            orbitLabel,
        });
    }, [data, layerVisible, selectedDate, mapLayerKey, onShowSarLayer]);

    const handleFetchSar = async () => {
        setTriggering(true);
        try {
            const end = new Date().toISOString().slice(0, 10);
            const startD = new Date();
            startD.setDate(startD.getDate() - 120);
            const start = startD.toISOString().slice(0, 10);

            const res = await sarApi.triggerJob(fieldId, {
                date_from: start,
                date_to: end,
                ...(orbitFilter !== "all" ? { orbit_state: orbitFilter } : {}),
            });
            toast.success(t("jobQueued"));
            setActiveJob({ id: res.job_id, status: "pending", type: "sar_fetch", created_at: new Date().toISOString() } as NdviJob);
            if (pollRef.current) clearInterval(pollRef.current);
            pollRef.current = setInterval(async () => {
                try {
                    const job = await jobsApi.get(res.job_id);
                    setActiveJob(job);
                    if (job.status === "completed" || job.status === "failed") {
                        if (pollRef.current) clearInterval(pollRef.current);
                        pollRef.current = null;
                        if (job.status === "completed") {
                            toast.success(t("jobComplete"));
                            await loadData();
                        } else {
                            toast.error(t("jobFailed"));
                        }
                        setTimeout(() => setActiveJob(null), 2500);
                    }
                } catch {
                    // continue polling
                }
            }, 3000);
        } catch {
            toast.error(t("jobFailed"));
        } finally {
            setTriggering(false);
        }
    };

    if (loading) {
        return (
            <div className="flex items-center justify-center py-12">
                <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
            </div>
        );
    }

    const items = data?.items ?? [];
    const activeObs: SarObservation | undefined =
        items.find((o) => o.acquisition_date === selectedDate) ?? items[items.length - 1];
    const jobRunning = activeJob && (activeJob.status === "pending" || activeJob.status === "running");

    return (
        <div className="space-y-4">
            {/* Header & Fetch action */}
            <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                    <Radio className="h-4 w-4 text-primary" />
                    <h3 className="text-xs font-semibold">{t("title")}</h3>
                </div>
                <Button
                    variant="outline"
                    size="sm"
                    className="h-7 px-2.5 text-xs"
                    onClick={handleFetchSar}
                    disabled={triggering || !!jobRunning}
                >
                    {triggering || jobRunning ? (
                        <Loader2 className="h-3.5 w-3.5 mr-1.5 animate-spin" />
                    ) : (
                        <RefreshCw className="h-3.5 w-3.5 mr-1.5" />
                    )}
                    {t("fetchBtn")}
                </Button>
            </div>

            {items.length === 0 ? (
                <div className="rounded-lg border bg-card p-4 text-center space-y-2">
                    <p className="text-xs font-medium">{t("noData")}</p>
                    <p className="text-[11px] text-muted-foreground">{t("noDataDesc")}</p>
                </div>
            ) : (
                <>
                    {/* Controls: Orbit Filter & Map Layer */}
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
                        <div className="flex gap-1 rounded-md border bg-surface-2 p-0.5">
                            {(["all", "descending", "ascending"] as const).map((orb) => (
                                <button
                                    key={orb}
                                    type="button"
                                    onClick={() => setOrbitFilter(orb)}
                                    className={cn(
                                        "px-2 py-0.5 rounded capitalize font-medium transition-colors",
                                        orbitFilter === orb
                                            ? "bg-background shadow-sm text-foreground"
                                            : "text-muted-foreground hover:text-foreground",
                                    )}
                                >
                                    {orb === "all" ? t("orbitAll") : orb}
                                </button>
                            ))}
                        </div>
                        <div className="flex items-center gap-1">
                            {(["VV", "VH", "RVI"] as const).map((k) => (
                                <button
                                    key={k}
                                    type="button"
                                    onClick={() => {
                                        setMapLayerKey(k);
                                        setLayerVisible(true);
                                    }}
                                    className={cn(
                                        "px-2 py-0.5 rounded border font-medium",
                                        mapLayerKey === k && layerVisible
                                            ? "bg-primary text-primary-foreground border-primary"
                                            : "bg-card text-muted-foreground",
                                    )}
                                >
                                    {k}
                                </button>
                            ))}
                            <button
                                type="button"
                                onClick={() => setLayerVisible((v) => !v)}
                                className="p-1 rounded border bg-card text-muted-foreground hover:text-foreground"
                                title={layerVisible ? t("hideOverlay") : t("showOverlay")}
                            >
                                {layerVisible ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                            </button>
                        </div>
                    </div>

                    {/* Active observation KPI grid */}
                    {activeObs && (
                        <div className="rounded-lg border bg-card p-3 space-y-2.5">
                            <div className="flex items-center justify-between text-[10px] text-muted-foreground">
                                <span className="font-medium text-foreground">
                                    {activeObs.acquisition_date} · {(activeObs.platform || "Sentinel-1").toUpperCase()} {activeObs.instrument_mode}
                                </span>
                                <span className="px-1.5 py-0.5 rounded bg-surface-2 capitalize">
                                    {activeObs.orbit_state}
                                    {activeObs.relative_orbit != null ? ` · Rel Orbit ${activeObs.relative_orbit}` : ""}
                                </span>
                            </div>

                            <div className="grid grid-cols-3 gap-2">
                                <div className="rounded border bg-surface-2/60 p-2 tabular-nums">
                                    <p className="text-[10px] text-muted-foreground">VV (dB)</p>
                                    <p className="text-sm font-bold">
                                        {activeObs.vv_db_mean != null ? activeObs.vv_db_mean.toFixed(2) : "—"}
                                    </p>
                                    {activeObs.delta_vv_db != null && (
                                        <p className="text-[9px] text-muted-foreground">
                                            Δ {activeObs.delta_vv_db >= 0 ? "+" : ""}{activeObs.delta_vv_db.toFixed(2)} dB
                                        </p>
                                    )}
                                </div>
                                <div className="rounded border bg-surface-2/60 p-2 tabular-nums">
                                    <p className="text-[10px] text-muted-foreground">VH (dB)</p>
                                    <p className="text-sm font-bold">
                                        {activeObs.vh_db_mean != null ? activeObs.vh_db_mean.toFixed(2) : "—"}
                                    </p>
                                    {activeObs.delta_vh_db != null && (
                                        <p className="text-[9px] text-muted-foreground">
                                            Δ {activeObs.delta_vh_db >= 0 ? "+" : ""}{activeObs.delta_vh_db.toFixed(2)} dB
                                        </p>
                                    )}
                                </div>
                                <div className="rounded border bg-surface-2/60 p-2 tabular-nums">
                                    <p className="text-[10px] text-muted-foreground">Dual-Pol RVI</p>
                                    <p className="text-sm font-bold">
                                        {activeObs.rvi_mean != null ? activeObs.rvi_mean.toFixed(3) : "—"}
                                    </p>
                                    {activeObs.vv_vh_ratio_linear != null && (
                                        <p className="text-[9px] text-muted-foreground">
                                            VV/VH: {activeObs.vv_vh_ratio_linear.toFixed(2)}
                                        </p>
                                    )}
                                </div>
                            </div>

                            {/* Explicitly labeled uncalibrated proxies */}
                            <div className="flex flex-wrap gap-1.5 text-[10px]">
                                {activeObs.radar_vegetation_proxy && (
                                    <span className="px-2 py-0.5 rounded bg-success-subtle text-success capitalize">
                                        {activeObs.radar_vegetation_proxy.replace(/_/g, " ")}
                                    </span>
                                )}
                                {activeObs.radar_moisture_proxy && (
                                    <span className="px-2 py-0.5 rounded bg-info-subtle text-info capitalize">
                                        {activeObs.radar_moisture_proxy.replace(/_/g, " ")}
                                    </span>
                                )}
                                {activeObs.valid_pixel_pct != null && (
                                    <span className="px-2 py-0.5 rounded bg-muted text-muted-foreground tabular-nums">
                                        {activeObs.valid_pixel_pct.toFixed(0)}% valid px · {activeObs.spatial_resolution_m}m
                                    </span>
                                )}
                            </div>
                        </div>
                    )}

                    {/* Time-series chart with mode switcher */}
                    <section className="space-y-1.5">
                        <div className="flex items-center justify-between">
                            <h4 className="text-xs font-semibold">{t("timeSeries")}</h4>
                            <div className="flex gap-1 rounded border bg-surface-2 p-0.5 text-[10px]">
                                <button
                                    type="button"
                                    onClick={() => setChartMode("backscatter")}
                                    className={cn(
                                        "px-2 py-0.5 rounded",
                                        chartMode === "backscatter"
                                            ? "bg-background shadow-sm font-medium"
                                            : "text-muted-foreground",
                                    )}
                                >
                                    VV / VH (dB)
                                </button>
                                <button
                                    type="button"
                                    onClick={() => setChartMode("rvi")}
                                    className={cn(
                                        "px-2 py-0.5 rounded",
                                        chartMode === "rvi"
                                            ? "bg-background shadow-sm font-medium"
                                            : "text-muted-foreground",
                                    )}
                                >
                                    RVI
                                </button>
                            </div>
                        </div>
                        <div className="rounded-lg border bg-card p-2">
                            <SarChart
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
                        <h4 className="text-xs font-semibold">{t("acquisitions")} ({items.length})</h4>
                        <div className="rounded-lg border bg-card max-h-40 overflow-y-auto divide-y text-[10px] tabular-nums">
                            {items.slice().reverse().map((o) => (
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
                                        {o.acquisition_date} · {o.orbit_state.slice(0, 4).toUpperCase()}
                                        {o.relative_orbit != null ? `#${o.relative_orbit}` : ""}
                                    </span>
                                    <span className="text-muted-foreground">
                                        VV {o.vv_db_mean?.toFixed(1) ?? "—"} · VH {o.vh_db_mean?.toFixed(1) ?? "—"} · RVI {o.rvi_mean?.toFixed(2) ?? "—"}
                                    </span>
                                </button>
                            ))}
                        </div>
                    </section>
                </>
            )}

            {/* Source, Preprocessing & Scientific Limitations */}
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
