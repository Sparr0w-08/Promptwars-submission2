import React, { useEffect, useRef, useState } from 'react';
import { Upload, MapPin, Download, ChevronDown } from 'lucide-react';
import type { LoadedMissionState } from '../types/mission';
import {
  downloadDetectionsCsv,
  downloadDetectionsGeoJson,
  downloadDispatchCsv,
  downloadDispatchJson,
  downloadFloodExtentGeoJson,
} from '../utils/exportDownloads';

interface TopBarProps {
  mission: LoadedMissionState;
  onOpenUpload: () => void;
  mapEngine: 'google' | 'leaflet';
  onToggleMapConfig: () => void;
  hasGoogleKey: boolean;
}

export const TopBar: React.FC<TopBarProps> = ({
  mission,
  onOpenUpload,
  mapEngine,
  onToggleMapConfig,
  hasGoogleKey,
}) => {
  const [exportOpen, setExportOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setExportOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onDocClick);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  return (
    <header className="sticky top-0 z-40 border-b border-slate-800/90 bg-[#0B111E]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-6 px-4 py-3 sm:px-6">
        {/* Zone 1: Single-line Wordmark */}
        <a
          href="#top"
          className="font-display text-base font-semibold tracking-tight text-slate-50 whitespace-nowrap shrink-0 sm:text-lg"
        >
          ISRO DMSP · Chennai Flood Command
        </a>

        {/* Zone 2: 4 concise single-line navigation links */}
        <nav
          aria-label="Workspace sections"
          className="hidden items-center gap-6 text-sm font-medium text-slate-400 lg:flex"
        >
          <a
            href="#tactical-map"
            className="hover:text-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            Tactical Map
          </a>
          <a
            href="#uav-feed"
            className="hover:text-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            UAV Feed
          </a>
          <a
            href="#commander-qa"
            className="hover:text-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            Commander Q&amp;A
          </a>
          <a
            href="#dispatch-table"
            className="hover:text-slate-100 transition-colors whitespace-nowrap shrink-0"
          >
            Dispatch Table
          </a>
        </nav>

        {/* Zone 3: Map Config, Export Data, Upload */}
        <div className="flex items-center gap-2.5 shrink-0">
          <button
            type="button"
            onClick={onToggleMapConfig}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700/80 bg-[#111827] px-3 py-2 text-xs font-medium text-slate-200 hover:border-slate-600 hover:bg-slate-800/70 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <MapPin className="h-3.5 w-3.5 text-sky-400" />
            <span>
              {mapEngine === 'google' && hasGoogleKey ? 'Google Maps' : 'Leaflet Map'}
            </span>
          </button>

          <div ref={menuRef} className="relative">
            <button
              type="button"
              onClick={() => setExportOpen((prev) => !prev)}
              aria-expanded={exportOpen}
              aria-haspopup="menu"
              aria-controls="export-data-menu"
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="h-3.5 w-3.5 text-emerald-400" />
              <span>Export Data</span>
              <ChevronDown className="h-3 w-3 opacity-80" />
            </button>

            {exportOpen && (
              <div
                id="export-data-menu"
                role="menu"
                aria-label="Export mission data"
                className="absolute right-0 mt-2 w-56 rounded-lg border border-slate-700 bg-[#0F172A] p-1.5 shadow-2xl z-[1100]"
              >
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    downloadDetectionsGeoJson(mission);
                    setExportOpen(false);
                  }}
                  className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-xs text-slate-200 hover:bg-slate-800 cursor-pointer"
                >
                  <span>Detections GeoJSON</span>
                  <span className="font-mono text-[10px] text-slate-400">.geojson</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    downloadDetectionsCsv(mission);
                    setExportOpen(false);
                  }}
                  className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-xs text-slate-200 hover:bg-slate-800 cursor-pointer"
                >
                  <span>Detections CSV</span>
                  <span className="font-mono text-[10px] text-slate-400">.csv</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    downloadFloodExtentGeoJson(mission);
                    setExportOpen(false);
                  }}
                  className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-xs text-slate-200 hover:bg-slate-800 cursor-pointer"
                >
                  <span>Flood Extent GeoJSON</span>
                  <span className="font-mono text-[10px] text-slate-400">.geojson</span>
                </button>
                <div className="my-1 border-t border-slate-800" />
                <button
                  type="button"
                  onClick={() => {
                    downloadDispatchJson(mission);
                    setExportOpen(false);
                  }}
                  className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-xs text-emerald-200 hover:bg-slate-800 cursor-pointer"
                >
                  <span>Dispatch Plan JSON</span>
                  <span className="font-mono text-[10px] text-emerald-400">.json</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    downloadDispatchCsv(mission);
                    setExportOpen(false);
                  }}
                  className="flex w-full items-center justify-between rounded-md px-3 py-2 text-left text-xs text-emerald-200 hover:bg-slate-800 cursor-pointer"
                >
                  <span>Dispatch Queue CSV</span>
                  <span className="font-mono text-[10px] text-emerald-400">.csv</span>
                </button>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={onOpenUpload}
            className="inline-flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-sky-400 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>Load Pipeline Outputs</span>
          </button>
        </div>
      </div>
    </header>
  );
};
