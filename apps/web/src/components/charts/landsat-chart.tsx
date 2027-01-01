"use client";

import React, { useMemo } from "react";
import ReactEChartsCore from "echarts-for-react/lib/core";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import {
    GridComponent,
    TooltipComponent,
    LegendComponent,
    DataZoomComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { LandsatObservation } from "@/lib/api";
import { tokenColor } from "@/lib/design-tokens";
import { axisLabel, baseTooltip, legendStyle, valueAxis } from "./chart-base";

echarts.use([
    LineChart,
    GridComponent,
    TooltipComponent,
    LegendComponent,
    DataZoomComponent,
    CanvasRenderer,
]);

interface LandsatChartProps {
    observations: LandsatObservation[];
    mode: "thermal" | "indices";
    selectedDate?: string | null;
    onDateSelect?: (date: string) => void;
    height?: number;
}

export default function LandsatChart({
    observations,
    mode,
    selectedDate,
    onDateSelect,
    height = 200,
}: LandsatChartProps) {
    const option = useMemo(() => {
        const validObs = observations.filter((o) => (o.valid_pixel_pct ?? 0) > 0);
        const lstColor = "#ea580c";
        const ndviColor = tokenColor("--sig-veg") || "#16a34a";
        const ndmiColor = tokenColor("--chart-1") || "#0284c7";
        const bsiColor = "#a16207";

        const series: any[] =
            mode === "thermal"
                ? [
                      {
                          name: "LST Mean (°C)",
                          type: "line",
                          data: validObs.map((o) => [o.acquisition_date, o.lst_c_mean]),
                          smooth: 0.2,
                          symbolSize: (val: any) => (val[0] === selectedDate ? 9 : 6),
                          lineStyle: { color: lstColor, width: 2.2 },
                          itemStyle: { color: lstColor },
                      },
                      {
                          name: "LST Median (°C)",
                          type: "line",
                          data: validObs.map((o) => [o.acquisition_date, o.lst_c_median]),
                          smooth: 0.2,
                          symbol: "circle",
                          symbolSize: 4,
                          lineStyle: { color: "#f59e0b", width: 1.5, type: "dashed" },
                          itemStyle: { color: "#f59e0b" },
                      },
                  ]
                : [
                      {
                          name: "NDVI",
                          type: "line",
                          data: validObs.map((o) => [o.acquisition_date, o.ndvi_mean]),
                          smooth: 0.2,
                          symbolSize: (val: any) => (val[0] === selectedDate ? 9 : 5),
                          lineStyle: { color: ndviColor, width: 2 },
                          itemStyle: { color: ndviColor },
                      },
                      {
                          name: "NDMI",
                          type: "line",
                          data: validObs.map((o) => [o.acquisition_date, o.ndmi_mean]),
                          smooth: 0.2,
                          symbolSize: (val: any) => (val[0] === selectedDate ? 9 : 5),
                          lineStyle: { color: ndmiColor, width: 2 },
                          itemStyle: { color: ndmiColor },
                      },
                      {
                          name: "BSI",
                          type: "line",
                          data: validObs.map((o) => [o.acquisition_date, o.bsi_mean]),
                          smooth: 0.2,
                          symbolSize: (val: any) => (val[0] === selectedDate ? 9 : 5),
                          lineStyle: { color: bsiColor, width: 1.8, type: "dashed" },
                          itemStyle: { color: bsiColor },
                      },
                  ];

        return {
            tooltip: {
                ...baseTooltip(),
                trigger: "axis",
            },
            legend: {
                ...legendStyle(),
                top: 0,
            },
            grid: {
                left: 44,
                right: 14,
                top: 28,
                bottom: 26,
            },
            xAxis: {
                type: "time",
                axisLabel: axisLabel(),
            },
            yAxis: valueAxis(
                mode === "thermal"
                    ? { name: "°C" }
                    : { min: -0.8, max: 1.0, name: "Index" },
            ),
            series,
        };
    }, [observations, mode, selectedDate]);

    const onEvents = useMemo(
        () => ({
            click: (params: any) => {
                if (onDateSelect && Array.isArray(params?.value) && typeof params.value[0] === "string") {
                    onDateSelect(params.value[0]);
                }
            },
        }),
        [onDateSelect],
    );

    return (
        <ReactEChartsCore
            echarts={echarts}
            option={option}
            style={{ height: `${height}px`, width: "100%" }}
            onEvents={onEvents}
            notMerge
        />
    );
}
